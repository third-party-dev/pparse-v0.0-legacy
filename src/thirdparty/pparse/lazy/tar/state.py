"""tar parser states (PLAN-tar §6).

The root walks 512-byte blocks: a zero block counts towards the end marker,
anything else becomes an entry child (header states, then ``Data``). Metadata
for the *next* entry (pax ``x``, GNU ``L``/``K``) is kept on the root value
under ``pending``. Member data is never read: ``Data`` creates a child
extraction (``Slice``, or ``Spliced`` with zero holes for sparse files) and
skips past it.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.tar import meta
from thirdparty.pparse.lib.derive import SourceWindow

log = logging.getLogger(__name__)

BLOCK = meta.BLOCK


class TarParsingState(pparse.State):
    """Base class of tar parser states."""


class TarParsingComplete(TarParsingState, pparse.CompleteState):
    """Terminal state: the node is complete."""


def _root_defaults(value: Dict[str, Any]) -> None:
    value.setdefault("entries", [])
    value.setdefault("globals", {})
    value.setdefault("end", None)
    value.setdefault("dialect", None)
    value.setdefault("recovered", [])
    value.setdefault("zero_run", 0)
    value.setdefault("pending", {"pax": {}, "pax_records": [], "long_name": None, "long_link": None})


def _padded(n: int) -> int:
    return -(-n // BLOCK) * BLOCK


def _number(records: Dict[str, str], key: str, default: Any, conv: Any, offset: int) -> Any:
    """A numeric pax record (``default`` when absent); a malformed value is a format error."""
    if key not in records:
        return default
    try:
        return conv(records[key])
    except ValueError:
        raise pparse.UnsupportedFormatException(f"bad pax {key}={records[key]!r}", offset=offset) from None


# ----- root -----


class TarParsingNext(TarParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        root = node._value
        _root_defaults(root)
        # The end of the data is not the end of the archive: a short or missing block is "not yet".
        block = ctx.peek_exact(BLOCK, "tar header block")
        if not any(block):
            ctx.skip(BLOCK)
            root["zero_run"] += 1
            if root["zero_run"] < 2:
                return pparse.AGAIN
            root["end"] = {"offset": ctx.tell() - 2 * BLOCK, "zero_blocks": 2}
            ctx._next_state(TarParsingPadding)
            return pparse.AGAIN
        root["zero_run"] = 0
        entry = ctx.parser().new_node(
            node, value={"index": len(root["entries"])}, state=TarParsingHeader, queue=True, required=True
        )
        root["entries"].append(entry)
        return pparse.AGAIN


class TarParsingPadding(TarParsingState):
    """After the two end blocks: count further zero blocks (record padding) and finish."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        while True:
            block = ctx.peek(BLOCK)
            if len(block) < BLOCK or any(block):
                break
            ctx.skip(BLOCK)
            node._value["end"]["zero_blocks"] += 1
        ctx._next_state(TarParsingComplete)
        return pparse.ASCEND


# ----- entry -----


def _dialect(root: Dict[str, Any], header: Dict[str, Any]) -> None:
    kind = header["dialect"]
    if header["typeflag"] in "xg" or kind == "ustar" and root.get("saw_pax"):
        kind = "pax"
        root["saw_pax"] = True
    if root["dialect"] is None:
        root["dialect"] = kind
    elif root["dialect"] != kind and not (kind == "ustar" and root["dialect"] == "pax"):
        root["dialect"] = "mixed"


class TarParsingHeader(TarParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        root = ctx.parent()._value
        block = ctx.read_exact(BLOCK, "tar header")
        try:
            header = meta.decode_header(block)
            ok = header["checksum_ok"]
        except pparse.UnsupportedFormatException:
            header, ok = None, False
        if not ok:
            if getattr(ctx.parser(), "recover", False):
                node._value.update({"type": "junk", "header_offset": node.tell(), "skipped": 0})
                ctx._next_state(TarParsingResync)
                return pparse.AGAIN
            raise pparse.UnsupportedFormatException("bad tar header checksum", offset=node.tell())
        flag = header["typeflag"]
        _dialect(root, header)
        pending = root["pending"]
        v = node._value
        v.update(
            {
                "header_offset": node.tell(),
                "data_offset": ctx.tell(),
                "header": header,
                "typeflag": flag,
                "type": meta.TYPE_NAMES.get(flag, "unknown"),
                "gnu_long": {"name": False, "link": False},
                "sparse": None,
                "data_child": None,
                "status": "partial",  # becomes "complete" when the entry has been read through
            }
        )
        if flag in meta.META_TYPES:
            v["path"] = header["name"]
            v["size"] = header["size"]
            if header["size"] > getattr(ctx.parser(), "max_meta", meta.MAX_META):
                raise pparse.UnsupportedFormatException("tar metadata entry too large", offset=node.tell())
            ctx._next_state(TarParsingMeta)
            return pparse.AGAIN
        records = {**root["globals"], **pending["pax"]}
        name = header["name"]
        if header.get("prefix"):
            name = header["prefix"] + "/" + name
        if pending["long_name"] is not None:
            name, v["gnu_long"]["name"] = pending["long_name"], True
        linkname = header["linkname"]
        if pending["long_link"] is not None:
            linkname, v["gnu_long"]["link"] = pending["long_link"], True
        path = records.get("GNU.sparse.name") or records.get("path") or name
        v.update(
            {
                "path": path,
                "linkpath": records.get("linkpath") or linkname or None,
                "size": _number(records, "size", header["size"], int, node.tell()),
                "mode": header["mode"],
                "uid": _number(records, "uid", header["uid"], int, node.tell()),
                "gid": _number(records, "gid", header["gid"], int, node.tell()),
                "uname": records.get("uname", header["uname"]),
                "gname": records.get("gname", header["gname"]),
                "mtime": _number(records, "mtime", float(header["mtime"]), float, node.tell()),
                "pax": dict(records),
            }
        )
        if flag in meta.NO_DATA_TYPES:
            v["size"] = 0
        sparse = None
        if flag == "S":
            sparse = {"map": list(header["sparse"]), "real_size": header["realsize"], "format": "gnu-old"}
        elif pending["pax_records"]:
            sparse = meta.pax_sparse(pending["pax_records"], offset=node.tell())
        v["sparse"] = sparse
        root["pending"] = {"pax": {}, "pax_records": [], "long_name": None, "long_link": None}
        if flag == "S" and header.get("isextended"):
            ctx._next_state(TarParsingGnuSparseExt)
        elif sparse is not None and sparse["format"] == "pax-1.0":
            ctx._next_state(TarParsingPaxSparseMap)
        else:
            ctx._next_state(TarParsingData)
        return pparse.AGAIN


class TarParsingMeta(TarParsingState):
    """pax ``x``/``g`` and GNU ``L``/``K`` entries: read the body, update the root's pending state."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        root = ctx.parent()._value
        v = node._value
        body = ctx.peek_exact(_padded(v["size"]), "tar metadata body")[: v["size"]]
        flag = v["typeflag"]
        if flag in "xg":
            records = meta.parse_pax(body)
            if flag == "x":
                root["pending"]["pax"].update(dict(records))
                root["pending"]["pax_records"] = list(root["pending"]["pax_records"]) + records
            else:
                root["globals"].update(dict(records))
            v["pax"] = dict(records)
        else:
            text = body.split(b"\0", 1)[0].decode("utf-8", "replace")
            root["pending"]["long_name" if flag == "L" else "long_link"] = text
            v["pax"] = None
        ctx.skip(_padded(v["size"]))
        v["status"] = "complete"
        ctx.finish(node)
        ctx._next_state(TarParsingComplete)
        return pparse.ASCEND


class TarParsingGnuSparseExt(TarParsingState):
    """GNU old sparse: one extension block per ``isextended`` flag, 21 more map entries each."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        v = node._value
        block = ctx.peek_exact(BLOCK, "GNU sparse extension block")
        ctx.skip(BLOCK)
        v["sparse"]["map"] = list(v["sparse"]["map"]) + meta.sparse_pairs(block[:504])
        v["data_offset"] = ctx.tell()
        if not block[504]:
            ctx._next_state(TarParsingData)
        return pparse.AGAIN


class TarParsingPaxSparseMap(TarParsingState):
    """pax 1.0: the sparse map is decimal text at the start of the data, padded to a block."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        v = node._value
        limit = min(v["size"], getattr(ctx.parser(), "max_meta", meta.MAX_META))
        window = BLOCK
        while True:
            data = ctx.peek(window)
            parsed = meta.parse_pax10_map(data)
            if parsed is not None:
                break
            if window >= limit:
                raise pparse.UnsupportedFormatException("pax 1.0 sparse map too large", offset=node.tell())
            if len(data) < window:
                raise ctx.not_enough(window, len(data), "pax 1.0 sparse map")
            window *= 2
        entries, used = parsed
        ctx.skip(used)
        v["sparse"]["map"] = entries
        v["data_offset"] = ctx.tell()
        v["map_length"] = used
        ctx._next_state(TarParsingData)
        return pparse.AGAIN


class TarParsingData(TarParsingState):
    """Create the data child (never read it), then skip past it. A cut makes the entry ``partial``."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        v = node._value
        source = ctx.parser().source()
        win = SourceWindow(source)
        stored = v["size"] - v.get("map_length", 0)
        if stored < 0:
            raise pparse.UnsupportedFormatException("tar size smaller than its sparse map", offset=node.tell())
        if v["type"] in ("file", "continuation", "unknown", "dumpdir", "volume") and v["data_child"] is None:
            v["data_child"] = _make_data_child(source, win, v, stored)
        end = v["data_offset"] + _padded(stored)
        # Complete only when the block padding is there too: skipping into missing data would
        # leave the position clamped at the end and misaligned after a resume.
        if stored and not win.read(end - 1, 1):
            v["status"] = "partial"
            raise ctx.not_enough(stored, 0, "tar member data")
        v["status"] = "complete"
        ctx.seek(end)
        ctx.finish(node)
        ctx._next_state(TarParsingComplete)
        return pparse.ASCEND


def _make_data_child(source: pparse.Extraction, win: SourceWindow, v: Dict[str, Any], stored: int) -> int:
    """Link the member's bytes as a child extraction of the tar and return its child index.

    A member that runs past the end of a tar nested in a container is cut there (its entry
    stays ``partial``), so its child never reads into the bytes after the tar.
    """
    name = f"{source.name()}/{v['path']}"
    sparse = v["sparse"]
    index = len(source.children())
    stored = win.bound(v["data_offset"], stored)
    if sparse is None:
        child = pparse.BytesExtraction.child_of(
            source,
            name,
            pparse.Range(source.data().open(v["data_offset"]), stored),
            provenance=pparse.Slice(source, v["data_offset"], stored),
        )
        return index
    meta.check_sparse_map(sparse["map"], sparse["real_size"])
    spliced = pparse.SplicedData(source.data())
    at, pos, left = 0, v["data_offset"], stored
    for off, length in sparse["map"]:
        spliced.add_zeros(off - at)
        take = min(length, left)
        if take:
            spliced.add(pos, take)
        at, pos, left = off + take, pos + take, left - take
        if take < length:
            break  # cut by the window: a prefix, not zeros where the data was
    else:
        spliced.add_zeros(sparse["real_size"] - at)
    spliced.finalize()
    child = pparse.BytesExtraction(
        name=name, reader=pparse.Range(spliced.open(), spliced.length), provenance=pparse.Spliced(source)
    )
    source.add_child(child)
    return index


class TarParsingResync(TarParsingState):
    """Recover mode: skip forward block by block to the next plausible header."""


    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        v = node._value
        while True:
            block = ctx.peek(BLOCK)
            if len(block) < BLOCK:
                raise ctx.not_enough(BLOCK, len(block), "tar header (resync)")
            if not any(block):
                break  # a zero block: maybe the end marker, which the root counts
            if meta.is_octal_field(block[100:108]) and meta.checksum_ok(block):
                break
            ctx.skip(BLOCK)
            v["skipped"] += BLOCK
        ctx.parent()._value["recovered"].append({"offset": v["header_offset"], "skipped": v["skipped"] + BLOCK})
        ctx.finish(node)
        ctx._next_state(TarParsingComplete)
        return pparse.ASCEND
