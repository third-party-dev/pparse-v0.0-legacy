"""RAR as a container: entries come from the parser's file headers (TASK-1 plan §8)."""

from __future__ import annotations

import zlib
from typing import Any, Dict, Iterator, List, Optional, Tuple

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.container import Container, EntryDesc, sample_reader
from thirdparty.pparse.lib.identify import PROBE_HEAD, PROBE_TAIL, ProbeInput

MODULE = "thirdparty.pparse.lazy.rar"
RESULT_KEY = "rar"


def rar_root(extraction: pparse.Extraction, load: bool = True) -> pparse.Node:
    """The rar parse of ``extraction`` (an existing result is reused); loads it, keeping what a cut leaves."""
    root = extraction.results().get(RESULT_KEY)
    if root is None:
        factory = pparse.default_registry().parser(MODULE)
        root = factory()(extraction, RESULT_KEY).new_result_root()
    if load:
        try:
            root.load()
        except pparse.EndOfDataException:
            pass  # a truncated archive: every complete header before the cut is listed
        except pparse.UnsupportedFormatException:
            pass  # e.g. encrypted headers: what was read before stays listed
    return root


def loaded(node: pparse.Node, key: str) -> Any:
    """A node's value, parsed again when it was unloaded (the scanner unloads to bound memory).

    A node whose parse is not finished keeps the partial value it has.
    """
    value = node._value
    if isinstance(value, dict) and key in value:
        return value
    try:
        return node.value
    except pparse.EndOfDataException:
        return node._value


def _child_named(parent: pparse.Extraction, name: str) -> Optional[pparse.Extraction]:
    for child in parent.children():
        if child.name() == name:
            return child
    return None


def run_extraction(extraction: pparse.Extraction, run: Dict[str, Any]) -> Optional[pparse.Extraction]:
    """The decoded output of a decode run as a child of its volume (made on first use, then reused).

    The packed data areas of the run's files, spliced together, are the input of a ``rar-run``
    ``Derived`` extraction; nothing is decoded until it is read. ``None`` for a run the codec
    cannot decode.
    """
    from thirdparty.pparse.lazy.rar.state import DECODERS

    if run["supported"] is not True or run["unpacked"] is None:
        return None
    # A run can still grow while its archive is being read: the name says how many files it has.
    name = f"{extraction.name()}#run{run['index']}+{len(run['entries'])}"
    source = _child_named(extraction, name + ".packed")
    if source is not None:
        return _child_named(source, name)
    data = extraction.data()
    spliced = pparse.SplicedData(data, [(pparse.SplicedData.DATA, at, size) for at, size in run["packed"]], complete=True)
    source = pparse.BytesExtraction(
        name=name + ".packed", reader=pparse.Range(spliced.open(), spliced.length), provenance=pparse.Spliced(extraction)
    )
    extraction.add_child(source)
    parser = extraction.results()[RESULT_KEY].ctx().parser()
    params = {
        "version": DECODERS[run["codec"]],
        "files": [{"pack": size, "size": after - before} for (_at, size), before, after in zip(
            run["packed"], run["offsets"], list(run["offsets"][1:]) + [run["unpacked"]]
        )],
        "dict": run["dict_size"],
        "dict_max": getattr(parser, "dict_max", 256 << 20),
    }  # fmt: skip
    derived = pparse.DerivedData(spliced, "rar-run", 0, spliced.length, run["unpacked"], params=params)
    return pparse.BytesExtraction.child_of(
        source,
        name,
        pparse.Range(derived.open(), run["unpacked"]),
        provenance=pparse.Derived(source, "rar-run", 0, spliced.length),
    )


def entry_extraction(extraction: pparse.Extraction, value: dict) -> Optional[pparse.Extraction]:
    """The readable bytes of an entry, or ``None`` (a directory, or data this parser does not decode).

    A stored member is a ``Slice`` of the archive. A compressed member is a ``Slice`` of its
    decode run's output (``run_extraction``), made on first use.
    """
    index = value.get("data_child")
    if index is not None:
        return extraction.children()[index]
    if value.get("run") is None or value.get("status") != "ok":
        return None
    root = loaded(extraction.results()[RESULT_KEY], "format")
    run = root["runs"][value["run"]]
    decoded = run_extraction(extraction, run)
    if decoded is None:
        return None
    name = f"{extraction.name()}/{value['name']}"
    offset = run["offsets"][run["entries"].index(value["index"])]
    for child in decoded.children():
        provenance = child.provenance()
        if child.name() == name and isinstance(provenance, pparse.Slice) and provenance.offset == offset:
            return child
    return pparse.BytesExtraction.child_of(
        decoded,
        name,
        pparse.Range(decoded.data().open(offset), value["size"]),
        provenance=pparse.Slice(decoded, offset, value["size"]),
    )


def logical_files(extraction: pparse.Extraction) -> List[Tuple[List[pparse.Extraction], Dict[str, Any]]]:
    """``(volume extractions, file)`` for every logical file of the archive or volume set at ``extraction``.

    ``file`` is a ``volumes.join`` file; ``file["pieces"][i]["volume"]`` indexes the volume list.
    """
    from thirdparty.pparse.lazy.rar.volumes import join, volume_roots

    volumes = volume_roots(extraction)
    extractions = [ex for ex, _root in volumes]
    return [(extractions, f) for f in join([loaded(root, "format") for _ex, root in volumes])]


def piece_extractions(volumes: List[pparse.Extraction], value: Dict[str, Any]) -> List[pparse.Extraction]:
    """The data areas of a file's pieces, in order (each a ``Slice`` of its volume)."""
    out = []
    for piece in value["pieces"]:
        volume = volumes[piece["volume"]]
        entry = loaded(loaded(volume.results()[RESULT_KEY], "format")["entries"][piece["index"]], "name")
        if entry["packed_child"] is not None:
            out.append(volume.children()[entry["packed_child"]])
    return out


def readable(value: Any) -> bool:
    """Whether a logical file's bytes can be read: stored or decodable, not encrypted, every piece here.

    A stored file that is cut short is readable as far as it goes; a compressed one only when whole.
    """
    return (
        isinstance(value, dict)
        and value.get("kind") in ("file", "symlink", "hardlink", "link")
        and not value.get("encrypted")
        and value.get("status") in (("ok", "partial") if value.get("method") == 0 else ("ok",))
        and not value.get("starts_earlier")
    )


class RarContainer(Container):
    """Lists the files that have an extraction of their own: stored, not encrypted, in one piece.

    The key of an entry is ``(volume extraction, entry value)``.
    """


    def entries(self, extraction: pparse.Extraction) -> Iterator[EntryDesc]:
        seen: dict = {}
        for volumes, f in logical_files(extraction):
            if not readable(f) or f["kind"] != "file" or len(f["pieces"]) != 1:
                continue
            if f["data_child"] is None and f["method"] == 0:
                continue
            path = f"{extraction.name()}/{f['name']}"
            count = seen.get(path, 0)
            seen[path] = count + 1
            if count:
                path = f"{path}#{count}"
            name = f["name"].replace("\\", "/").rsplit("/", 1)[-1]
            yield EntryDesc(name, path, f["size"], False, (volumes[f["pieces"][0]["volume"]], f))


    def sample(
        self, extraction: pparse.Extraction, entry: EntryDesc, head: int = PROBE_HEAD, tail: int = PROBE_TAIL
    ) -> ProbeInput:
        child = entry_extraction(*entry.key)
        size = child.open().length() if entry.size is None else entry.size
        return sample_reader(entry.name, entry.path, child.open(), size, head, tail, MODULE)


    def read(self, extraction: pparse.Extraction, entry: EntryDesc, max_bytes: int) -> bytes:
        if entry.size is not None and entry.size > max_bytes:
            raise ValueError(f"{entry.path} is {entry.size} bytes (> {max_bytes})")
        pparse.memory.admit(entry.size or 0, "read entry")
        value = entry.key[1]
        child = entry_extraction(*entry.key)
        if child is None:
            raise pparse.UnsupportedFormatException(f"rar member {value['name']!r} cannot be decoded")
        try:
            data = bytes(child.open().peek(entry.size))
        except ValueError as e:  # the decoded stream does not fit its declared size
            raise pparse.UnsupportedFormatException(f"corrupt rar member {value['name']!r} ({e})") from None
        whole = value.get("status") == "ok" and len(data) == value.get("size")
        if whole and value.get("crc") is not None and zlib.crc32(data) != value["crc"]:
            raise pparse.UnsupportedFormatException(f"crc mismatch in rar member {value['name']!r}")
        return data


    def open_entry(self, extraction: pparse.Extraction, entry: Any) -> pparse.Extraction:
        return entry_extraction(*entry.key)
