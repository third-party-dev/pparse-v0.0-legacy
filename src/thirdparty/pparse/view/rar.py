"""View of RAR archives: entries, readable members, decode runs, status."""

from __future__ import annotations

import logging
import os
import zlib
from typing import Any, Dict, List, Optional, Sequence

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.rar.container import entry_extraction, loaded, logical_files, piece_extractions, readable
from thirdparty.pparse.lazy.rar.volumes import volume_key, volume_roots, volume_sets
from thirdparty.pparse.view.base import View

log = logging.getLogger(__name__)


class Rar(View):
    """RAR archives (RAR5 and RAR 1.5-4.x). Compressed members are decoded on read; encrypted ones are listed.

    ``recover=True`` goes on after a damaged header (see ``lazy/rar``); ``status()["recovered"]`` says what was skipped.
    """

    PARSER_MODULE = "thirdparty.pparse.lazy.rar"
    RESULT_KEY = "rar"
    DEFAULT_NAME = "unnamed.rar"


    def __init__(self, *args: Any, recover: bool = False, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.recover = recover


    def parser_options(self, fname: str) -> Dict[str, Any]:
        return {**super().parser_options(fname), "recover": self.recover}


    def _root(self) -> Dict[str, Any]:
        value = loaded(self.root_node(), "format")
        return value if isinstance(value, dict) else {}


    def open_fpath(self, fpath: str, recursion: Optional[pparse.RecursionControl] = None, volumes: bool = True) -> Any:
        """Parse the archive at ``fpath``. The first volume of a set brings in the later volumes beside it."""
        if volumes:
            directory, name = os.path.split(fpath)
            try:
                names = os.listdir(directory or ".")
            except OSError:
                names = []
            for found in volume_sets(names):
                if found["first"] == name and found["members"]:
                    later = [os.path.join(directory, n) for _number, n in sorted(found["members"].items())]
                    return self.open_volumes([fpath, *later], recursion=recursion, missing=found["missing"])
        return super().open_fpath(fpath, recursion=recursion)


    def open_volumes(
        self, paths: Sequence[str], recursion: Optional[pparse.RecursionControl] = None, missing: Sequence[int] = ()
    ) -> Any:
        """Parse a volume set given as file paths (put in volume order when the names say it)."""

        def extraction(path: str) -> pparse.BytesExtraction:
            data = pparse.FileData(path=path)
            return pparse.BytesExtraction(name=path, reader=pparse.Range(data.open(), data.length))

        keys = [volume_key(os.path.basename(path)) for path in paths]
        if all(keys) and len({key[:2] for key in keys if key}) == 1:
            paths = [path for _key, path in sorted(zip(keys, paths), key=lambda item: item[0][2])]  # type: ignore[index]
        anchor = extraction(paths[0])
        members = {f"vol{i + 2}": extraction(path) for i, path in enumerate(paths[1:])}
        self.errors = []
        self._extraction = pparse.GroupExtraction(anchor, members)
        try:
            factory = pparse.default_registry().parser(self.PARSER_MODULE)
            options = {**self.parser_options(paths[0]), "missing_volumes": list(missing)}
            factory(**options)(self._extraction, self.RESULT_KEY).new_result_root().load(recursion=recursion)
        except pparse.EndOfDataException as e:
            self._record(e)
        except Exception as e:
            self._record(e)
            if not self.tolerant:
                raise
        return self


    def entries(self) -> List[Dict[str, Any]]:
        """Every file and service block's value of the first volume, in archive order."""
        values = [loaded(n, "name") for n in self._root().get("entries", [])]
        return [v for v in values if isinstance(v, dict) and "name" in v]


    def _logical(self) -> List[Any]:
        return logical_files(self._extraction)


    def files(self) -> List[Dict[str, Any]]:
        """Files, directories and links of the archive or volume set; a split file is one item with ``pieces``."""
        return [f for _volumes, f in self._logical()]


    def _find(self, name: str) -> Any:
        found = [(volumes, f) for volumes, f in self._logical() if f["name"] == name]
        if not found:
            raise KeyError(name)
        return found[-1]


    def file(self, name: str) -> Dict[str, Any]:
        """The last file called ``name`` (a later one replaces an earlier one, as when extracting)."""
        return self._find(name)[1]


    def open(self, name: str) -> pparse.Reader:
        """A ``Reader`` over a member's bytes.

        Raises ``ValueError`` when the member has no byte stream of its own: it needs a decoder,
        or it is split over volumes (``read`` joins the pieces of a stored split file).
        """
        volumes, f = self._find(name)
        child = entry_extraction(volumes[f["pieces"][0]["volume"]], f) if readable(f) and len(f["pieces"]) == 1 else None
        if child is None:
            raise ValueError(f"{name} cannot be opened: {f['kind']}, status {f['status']}, {len(f['pieces'])} piece(s)")
        return child.open()


    def read(self, name: str) -> bytes:
        """A member's bytes (the pieces of a split file joined), with the CRC-32 checked when the member is whole."""
        volumes, f = self._find(name)
        if not readable(f):
            raise ValueError(f"{name} cannot be read: {f['kind']}, status {f['status']}")
        if f["method"] != 0:
            pparse.memory.admit(f["size"], "read rar member")
            try:
                data = bytes(self.open(name).peek(f["size"]))
            except ValueError as e:  # the decoded stream does not fit its declared size
                raise pparse.UnsupportedFormatException(f"corrupt rar member {name!r} ({e})") from None
        else:
            pparse.memory.admit(f["known_packed"], "read rar member")
            data = b"".join(bytes(child.open().peek(child.open().length())) for child in piece_extractions(volumes, f))
        if f["status"] == "ok" and f["crc"] is not None and zlib.crc32(data) != f["crc"]:
            raise pparse.UnsupportedFormatException(f"crc mismatch in rar member {name!r}")
        return data


    def runs(self) -> List[Dict[str, Any]]:
        """Decode runs: the compressed files that share one decoder state."""
        return [dict(run) for run in self._root().get("runs", [])]


    def comment(self) -> Optional[bytes]:
        """The archive comment (the ``CMT`` service block) when it is stored uncompressed."""
        for e in self.entries():
            if e["kind"] == "service" and e["service"] == "CMT" and e["method"] == 0 and not e["encrypted"]:
                child = self._extraction.children()[e["packed_child"]] if e["packed_child"] is not None else None
                return b"" if child is None else bytes(child.open().peek(e["packed_size"])).rstrip(b"\0")
        return None


    def volumes(self) -> List[Dict[str, Any]]:
        """One item for each volume that is here: name, numbers from the headers, and how far its parse got."""
        out = []
        for extraction, root in volume_roots(self._extraction, load=False):
            value = loaded(root, "format")
            value = value if isinstance(value, dict) else {}
            main, end = value.get("main") or {}, value.get("end")
            out.append(
                {
                    "name": extraction.anchor().name() if isinstance(extraction, pparse.GroupExtraction) else extraction.name(),
                    "format": value.get("format"),
                    "volume": main.get("volume"),
                    "volume_number": main.get("volume_number"),
                    "entries": len(value.get("entries", [])),
                    "complete": end is not None,
                    "more_volumes": bool(end and end["more_volumes"]),
                }
            )
        return out


    def status(self) -> Dict[str, Any]:
        root = self._root()
        files = self.files()
        by_status: Dict[str, List[str]] = {}
        for f in files:
            by_status.setdefault(f["status"], []).append(f["name"])
        volumes = self.volumes()
        missing = list(root.get("missing_volumes", []))
        if volumes and volumes[-1]["more_volumes"] and not missing:
            missing = [len(volumes) + 1]  # the last volume here says another follows
        return {
            "format": root.get("format"),
            "entries": len(self.entries()),
            "files": len(files),
            "main": root.get("main"),
            "end": root.get("end"),
            "truncated": any(not v["complete"] for v in volumes),
            "headers_encrypted": bool(root.get("headers_encrypted")),
            "recovered": [dict(r) for r in root.get("recovered", [])],
            "encrypted": by_status.get("encrypted", []),
            "partial": by_status.get("partial", []),
            "missing": by_status.get("missing", []),
            "unsupported": by_status.get("unsupported", []),
            "volumes": [v["name"] for v in volumes],
            "missing_volumes": missing,
            "complete": self.complete and all(v["complete"] for v in volumes) and not missing,
        }
