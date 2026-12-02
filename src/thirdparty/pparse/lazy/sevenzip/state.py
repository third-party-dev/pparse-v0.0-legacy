"""7z parser states (PLAN-7z §7, phases 1-2).

``Signature`` reads the 32-byte start header; ``SeekHeader`` reads and CRC-checks the next
header (an ``EncodedHeader`` is decoded through the ``7z-folder`` codec first) and lays out
folders and files. No data folder is decoded while parsing: files of a Copy folder become
``Slice`` children of the archive; a folder the ``7z-folder`` codec can decode becomes a
``Derived`` child of the archive, and its files ``Slice`` children of that folder's output.
Other folders are listed with the reason they are unsupported.
"""

from __future__ import annotations

import logging
import zlib
from typing import Any, Dict, List

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.sevenzip import meta
from thirdparty.pparse.lib.derive import SourceWindow

log = logging.getLogger(__name__)

DEFAULT_MAX_HEADER = 64 << 20


class SevenZipParsingState(pparse.State):
    """Base class of 7z parser states."""


class SevenZipParsingComplete(SevenZipParsingState, pparse.CompleteState):
    """Terminal state: the node is complete."""


class SevenZipParsingSignature(SevenZipParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        sig = meta.parse_signature(ctx.peek_exact(meta.SIGNATURE_LEN, "7z signature header"))
        nh = sig["next_header"]
        ctx.skip(meta.SIGNATURE_LEN)
        node._value.update(
            {
                "signature": sig,
                "base": node.tell(),
                "expected_size": meta.SIGNATURE_LEN + nh["offset"] + nh["size"],
                "header_encoded": False,
                "header_crc_ok": None,
                "truncated": False,
                "recovered": None,
                "pack": {"pos": 0, "sizes": [], "crcs": []},
                "folders": [],
                "files": [],
            }
        )
        ctx._next_state(SevenZipParsingSeekHeader)
        return pparse.AGAIN


class SevenZipParsingSeekHeader(SevenZipParsingState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        root = node._value
        nh = root["signature"]["next_header"]
        if nh["size"] == 0:  # an empty archive has no header
            root["header_crc_ok"] = True
            ctx._next_state(SevenZipParsingComplete)
            return pparse.AGAIN
        if nh["size"] > getattr(ctx.parser(), "max_header", DEFAULT_MAX_HEADER):
            raise pparse.UnsupportedFormatException(f"7z next header of {nh['size']} bytes exceeds the limit")
        pparse.memory.admit(nh["size"], "7z header")
        ctx.seek(root["base"] + meta.SIGNATURE_LEN + nh["offset"])
        win = SourceWindow(ctx.parser().source())
        if win.ends_at(ctx.tell() + nh["size"] - 1):
            root["truncated"] = True  # the data ends before the header: what is there is all there will be
            if getattr(ctx.parser(), "recover", True) and root["recovered"] is None:
                root["recovered"] = _recover(
                    ctx.parser().source(), root, win, getattr(ctx.parser(), "recover_dict_max", meta.RECOVER_DICT_MAX)
                )
        raw = bytes(ctx.peek_exact(nh["size"], "7z next header"))
        _drop_recovery(ctx.parser().source(), root)  # the header is here after all (data was appended)
        root["header_crc_ok"] = zlib.crc32(raw) & 0xFFFFFFFF == nh["crc"]
        if not root["header_crc_ok"]:
            raise pparse.UnsupportedFormatException("7z next header CRC mismatch", offset=node.tell())
        for _ in range(4):  # 7-Zip writes one level; a few more are tolerated
            if raw[:1] != bytes([meta.K_ENCODED_HEADER]):
                break
            raw = _decode_header(ctx, root, raw)
            root["header_encoded"] = True
        header = meta.parse_header(raw)
        _layout(ctx.parser().source(), root, header)
        ctx._next_state(SevenZipParsingComplete)
        return pparse.AGAIN


def _recover(source: pparse.Extraction, root: Dict[str, Any], win: SourceWindow, dict_max: int) -> Any:
    """Headerless recovery (PLAN-7z §8): a cut archive's packed data, decoded from its start.

    The archive's directory is at its end, so a cut archive has none; the packed data starts at
    byte 32. ``meta.recover_params`` guesses its coder (LZMA2, LZMA1, Copy) and the result is a
    ``Derived`` child ``<archive>#recovered`` over the rest of the data (labelled heuristic: no
    names or sizes). Returns ``{"method", "child"}``, or ``None`` if there is too little data.
    """
    start = root["base"] + meta.SIGNATURE_LEN
    head = win.read(start, 1 << 20)
    params = meta.recover_params(head, dict_max)
    if params is None:
        return None
    method = params["recovery"]
    derived = pparse.DerivedData(win.data, "7z-folder", start, None, None, params=params)
    index = len(source.children())
    pparse.BytesExtraction.child_of(
        source,
        f"{source.name()}#recovered",
        pparse.Range.open_ended(derived.open()),
        provenance=pparse.Derived(source, "7z-folder", start, None),
    )
    log.info("7z %s: header missing; recovering the packed data as %s", source.name(), method)
    return {"method": method, "child": index}


def _drop_recovery(source: pparse.Extraction, root: Dict[str, Any]) -> None:
    """The real header was read: a recovered stream from an earlier, shorter look is stale."""
    found = root.get("recovered")
    if found is not None:
        source.remove_child(source.children()[found["child"]])
        root["recovered"] = None
    root["truncated"] = False


def _decode_header(ctx: pparse.NodeContext, root: Dict[str, Any], raw: bytes) -> bytes:
    """Decode a ``kEncodedHeader``: its folder's output is the next header."""
    info = meta.parse_encoded_header(raw)
    folder = info["folders"][0]
    try:
        params = meta.folder_params(folder)
    except pparse.UnsupportedFormatException as e:
        what = "encrypted" if any(c["name"] == "7zAES" for c in folder["coders"]) else "unsupported"
        raise pparse.UnsupportedFormatException(f"7z {what} header ({e})") from None
    limit = getattr(ctx.parser(), "max_header", DEFAULT_MAX_HEADER)
    packed_size = info["pack_sizes"][folder["packed"][0]] if info["pack_sizes"] else 0
    if params["size"] > limit or packed_size > limit:
        raise pparse.UnsupportedFormatException(f"7z encoded header of {params['size']} bytes exceeds the limit")
    pparse.memory.admit(params["size"] + packed_size, "7z encoded header")
    ctx.seek(root["base"] + meta.SIGNATURE_LEN + info["pack_pos"])
    packed = bytes(ctx.peek_exact(packed_size, "7z encoded header data"))
    from thirdparty.pparse.lib.codecs import codec

    decoded = codec("7z-folder").decompress(packed, params)
    if folder["crc"] is not None and zlib.crc32(decoded) & 0xFFFFFFFF != folder["crc"]:
        raise pparse.UnsupportedFormatException("7z encoded header CRC mismatch")
    return decoded


def _folder_support(folder: Dict[str, Any]) -> Any:
    """``True`` (Copy, or the ``7z-folder`` codec decodes it) or ``"unsupported: <reason>"``."""
    if _is_copy(folder):
        return True
    try:
        folder["params"] = meta.folder_params(folder)
    except pparse.UnsupportedFormatException as e:
        return f"unsupported: {e}"
    return True


def _is_copy(folder: Dict[str, Any]) -> bool:
    return len(folder["coders"]) == 1 and folder["coders"][0]["engine"] == "stored" and not folder["bind_pairs"]


def _layout(source: pparse.Extraction, root: Dict[str, Any], header: Dict[str, Any]) -> None:
    """Build the folders and file entries, with their data children (nothing is decoded)."""
    streams = header["streams"]
    base = root["base"] + meta.SIGNATURE_LEN
    win = SourceWindow(source)
    folders: List[Dict[str, Any]] = []
    sub = {"counts": [], "sizes": [], "crcs": []}
    if streams is not None:
        root["pack"] = {"pos": streams["pack_pos"], "sizes": streams["pack_sizes"], "crcs": streams["pack_crcs"]}
        pos, k = base + streams["pack_pos"], 0
        for f in streams["folders"]:
            packs = []
            for _ in f["packed"]:
                packs.append((pos, streams["pack_sizes"][k]))
                pos += streams["pack_sizes"][k]
                k += 1
            f["pack_streams"] = packs
            f["unpack_size"] = f["unpack_sizes"][meta.main_out_stream(f)]
            f["supported"] = _folder_support(f)
            f["solid_files"] = 0
            f["data_child"] = None
            folders.append(f)
        sub = streams["substreams"] or {
            "counts": [1] * len(folders),
            "sizes": [[f["unpack_size"]] for f in folders],
            "crcs": [f["crc"] for f in folders],
        }
    files = header["files"]
    cursor = {"folder": 0, "stream": 0, "crc": 0, "offset": 0}
    for i, f in enumerate(files):
        f.update(
            {"index": i, "size": 0, "crc": None, "folder": None, "offset_in_folder": None, "data_child": None, "folder_child": None}
        )
        f["is_dir"] = f["empty_stream"] and not f["empty_file"] and not f["anti"]
        if f["empty_stream"]:
            f["status"] = "dir" if f["is_dir"] else ("anti" if f["anti"] else "empty")
            if f["status"] == "empty":
                f["data_child"] = _slice_child(source, f, base, 0, 0)
            continue
        while cursor["folder"] < len(folders) and cursor["stream"] >= sub["counts"][cursor["folder"]]:
            cursor["folder"] += 1
            cursor["stream"] = cursor["offset"] = 0
        if cursor["folder"] >= len(folders):
            raise pparse.UnsupportedFormatException("7z file entries outside any folder stream")
        fi, si = cursor["folder"], cursor["stream"]
        f["folder"], f["size"], f["offset_in_folder"] = fi, sub["sizes"][fi][si], cursor["offset"]
        f["crc"] = sub["crcs"][sum(sub["counts"][:fi]) + si]
        folders[fi]["solid_files"] += 1
        cursor["stream"] += 1
        cursor["offset"] += f["size"]
        folder = folders[fi]
        if folder["supported"] is not True:
            f["status"] = "unsupported"
            continue
        start, size = folder["pack_streams"][0]
        if size and not win.read(start + size - 1, 1):
            f["status"] = "missing"  # the folder's packed data is not (all) there
            continue
        f["status"] = "ok"
        if _is_copy(folder):
            f["data_child"] = _slice_child(source, f, start, f["offset_in_folder"], f["size"])
        else:
            folder_ex = _folder_child(source, folder, fi, win)
            f["folder_child"] = folder["data_child"]
            f["data_child"] = _slice_child(folder_ex, f, 0, f["offset_in_folder"], f["size"], source.name())
    root["folders"] = folders
    root["files"] = files


def _folder_child(source: pparse.Extraction, folder: Dict[str, Any], index: int, win: SourceWindow) -> pparse.Extraction:
    """The folder's decoded output as a ``Derived`` (``7z-folder``) child of the archive, made once."""
    if folder["data_child"] is None:
        start, size = folder["pack_streams"][0]
        unpack = folder["unpack_size"]
        derived = pparse.DerivedData(win.data, "7z-folder", start, size, unpack, crc32=folder["crc"], params=folder["params"])
        folder["data_child"] = len(source.children())
        pparse.BytesExtraction.child_of(
            source,
            f"{source.name()}#folder{index}",
            pparse.Range(derived.open(), unpack),
            provenance=pparse.Derived(source, "7z-folder", start, size, folder["crc"]),
        )
    return source.children()[folder["data_child"]]


def _slice_child(
    source: pparse.Extraction, f: Dict[str, Any], start: int, offset: int, size: int, archive: str = ""
) -> int:
    index = len(source.children())
    pparse.BytesExtraction.child_of(
        source,
        f"{archive or source.name()}/{f['name']}",
        pparse.Range(source.data().open(start + offset), size),
        provenance=pparse.Slice(source, start + offset, size),
    )
    return index
