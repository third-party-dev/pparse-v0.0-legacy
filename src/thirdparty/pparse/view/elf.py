"""Locate sections and symbols in an ELF extraction."""

from __future__ import annotations

from typing import Any, Iterator, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.elf import INFO, meta
from thirdparty.pparse.lazy.elf.state import load_range, provenance
from thirdparty.pparse.lib.derive import source_window
from thirdparty.pparse.view.base import View


class Elf(View):
    """ELF headers and extraction-relative byte ranges.

    Listing headers, regions and problems does not load section contents.
    Symbol lookup loads the relevant symbol tables; metadata loads the
    dynamic, note and comment sections.
    """

    PARSER_MODULE = "thirdparty.pparse.lazy.elf"
    RESULT_KEY = "elf"
    DEFAULT_NAME = "unnamed.elf"

    def from_data(
        self, data: Any, fname: Optional[str] = None, recursion: Optional[pparse.RecursionControl] = None
    ) -> Elf:
        if recursion is None:
            recursion = pparse.RecursionControl(max_depth=INFO.default_load.depth)
        return super().from_data(data, fname=fname, recursion=recursion)

    @property
    def header(self) -> Optional[dict]:
        return self.root_node()._value.get("header")

    def _table(self, key: str) -> list:
        node = self.root_node()._value.get(key)
        return node._value if node is not None else []

    def sections(self) -> list[dict]:
        """Section headers, including sections with no file bytes."""
        return self._table("section_headers")

    def segments(self) -> list[dict]:
        return self._table("program_headers")

    def _contents(self) -> list[pparse.Node]:
        return self.root_node()._value.get("sections", [])

    @staticmethod
    def _load(node: pparse.Node) -> Any:
        if not node.is_complete():
            try:
                node.load()
            except pparse.EndOfDataException:
                pass
        return node._value

    def symbols(self, dynamic: bool = True) -> Iterator[dict]:
        """Yield entries from the dynamic tables, or static tables when dynamic is false."""
        sections = self.sections()
        kind = meta.SHT_DYNSYM if dynamic else meta.SHT_SYMTAB
        for node in self._contents():
            ctx = node.ctx()
            if ctx.layout_field("kind") != "symtab":
                continue
            index = ctx.layout_field("index")
            if index < 0:
                if not dynamic:
                    continue
            elif sections[index]["sh_type"] != kind:
                continue
            value = self._load(node)
            if isinstance(value, list):
                yield from value

    def _symbol_offset(self, symbol: dict) -> Optional[int]:
        index, address, size = (symbol[key] for key in ("shndx", "value", "size"))
        if index == 0 or (index >= meta.SHN_LORESERVE and not symbol.get("extended_index")):
            return None
        relocatable = self.header["e_type"] == 1
        sections = self.sections()
        tls = symbol["type"] == meta.STT_TLS
        if tls and not relocatable:
            # In a linked file the value is relative to the PT_TLS template.
            template = next(
                (
                    item
                    for item in self.segments()
                    if item["p_type"] == meta.PT_TLS
                    and item["file_valid"]
                    and address < item["p_filesz"]
                    and size <= item["p_filesz"] - address
                ),
                None,
            )
            if template is None:
                return None
            if not sections:
                return template["p_offset"] + address
            address += template["p_vaddr"]
        if not sections:
            if symbol.get("extended_index") or relocatable:
                return None
            extent = load_range(self.segments(), address, size)
            return None if extent is None else extent[0]
        if index >= len(sections):
            return None
        section = sections[index]
        if not section["file_valid"] or section["sh_flags"] & meta.SHF_COMPRESSED:
            return None
        if tls and not section["sh_flags"] & meta.SHF_TLS:
            return None
        if not relocatable:
            address -= section["sh_addr"]
        if 0 <= address and address + size <= section["sh_size"]:
            return section["sh_offset"] + address
        return None

    def symbol(self, name: str) -> Optional[dict]:
        """Find a named symbol, preferring a definition backed by file bytes."""
        first = None
        for dynamic in (True, False):
            for item in self.symbols(dynamic=dynamic):
                if item["name"] == name:
                    offset = self._symbol_offset(item)
                    result = dict(item, offset=offset, length=item["size"])
                    if offset is not None:
                        return result
                    if first is None:
                        first = result
        return first

    def section(self, name: str) -> Optional[dict]:
        """Find a named section and report its file offset and length."""
        for item in self.sections():
            if item["name"] == name:
                return dict(
                    item,
                    offset=item["sh_offset"] if item["file_valid"] else None,
                    length=item["sh_size"],
                )
        return None

    def _reader(self, item: Optional[dict]) -> Optional[pparse.Range]:
        if item is None or item["offset"] is None:
            return None
        data, start, _size = source_window(self._extraction)
        return pparse.Range(data.open(start + item["offset"]), item["length"])

    def symbol_reader(self, name: str) -> Optional[pparse.Range]:
        return self._reader(self.symbol(name))

    def section_reader(self, name: str) -> Optional[pparse.Range]:
        return self._reader(self.section(name))

    @property
    def metadata(self) -> dict:
        value = self.root_node()._value
        if "metadata" not in value:
            return {}
        for node in self._contents():
            if node.ctx().layout_field("kind") in ("dynamic", "notes", "comment"):
                self._load(node)
        return provenance(value)

    def problems(self) -> list[dict]:
        """Problems found so far, including those from opened sections."""
        root = self.root_node()
        found = [*root._value.get("problems", []), *root.ctx().problems]
        for key in ("program_headers", "section_headers"):
            node = root._value.get(key)
            if node is not None:
                found.extend(node.ctx().problems)
        for node in self._contents():
            found.extend(node.ctx().problems)
        # The root can also report the same diagnostics from its child nodes.
        unique = {(p["what"], p["offset"], p["reason"]): p for p in found}
        return list(unique.values())

    def _header_ranges(self) -> Iterator[tuple[int, int, str]]:
        if self.header is None:
            return
        if not meta.version_supported(self.header):
            yield 0, meta.IDENT_SIZE, "ELF identification"
            return
        layout = meta.LAYOUTS[self.header["class"], self.header["byteorder"]]
        yield 0, layout["header"].size, "header"
        for key in ("program_headers", "section_headers"):
            node = self.root_node()._value.get(key)
            if node is None:
                continue
            ctx = node.ctx()
            width = layout[key].size
            stride = ctx.layout_field("entsize")
            address = ctx.layout_field("address")
            if width == stride:
                yield address, width * len(node._value), key
            else:
                for index in range(len(node._value)):
                    yield address + index * stride, width, key

    def _located(self) -> Iterator[tuple[int, int, str]]:
        yield from self._header_ranges()
        if self.header is None or not meta.version_supported(self.header):
            return
        layout = meta.LAYOUTS[self.header["class"], self.header["byteorder"]]
        sections = self.sections()
        if sections:
            for node in self._contents():
                ctx = node.ctx()
                index = ctx.layout_field("index")
                item = sections[index]
                name = item["name"] or f"section {index}"
                kind = ctx.layout_field("kind")
                address = ctx.layout_field("address")
                stride = ctx.layout_field("entsize")
                if kind in ("symtab", "dynamic") and stride > layout[kind].size:
                    for record in range(ctx.layout_field("count")):
                        yield address + record * stride, layout[kind].size, name
                else:
                    yield address, ctx.layout_field("size"), name
        else:
            for item in self.segments():
                if item["file_valid"] and item["p_type"]:
                    yield item["p_offset"], item["p_filesz"], item["type_name"]

    def _understood(self) -> Iterator[tuple[int, int, str]]:
        yield from self._header_ranges()
        if self.header is None or not meta.version_supported(self.header):
            return
        layout = meta.LAYOUTS[self.header["class"], self.header["byteorder"]]
        sections = self.sections()
        for node in self._contents():
            ctx = node.ctx()
            index = ctx.layout_field("index")
            kind = ctx.layout_field("kind")
            address = ctx.layout_field("address")
            size = ctx.layout_field("size")
            name = kind
            if index >= 0:
                item = sections[index]
                name = item["name"] or f"section {index}"
                if "compression" in item:
                    yield address, layout["compression"].size, f"{name} compression header"
            if kind == "strtab" or (kind == "comment" and node.is_complete()):
                yield address, size, name
            elif kind in ("symtab", "dynamic"):
                width = layout[kind].size
                stride = ctx.layout_field("entsize")
                count = (
                    ctx.layout_field("count")
                    if kind == "symtab"
                    else (len(node._value) if isinstance(node._value, list) else 0)
                )
                if stride == width:
                    yield address, count * width, name
                else:
                    for record in range(count):
                        yield address + record * stride, width, name
                if index < 0 and kind == "dynamic" and ctx.layout_field("strtab"):
                    offset, length = ctx.layout_field("strtab")
                    yield offset, length, "dynamic strings"
            elif kind == "notes" and isinstance(node._value, list):
                for note in node._value:
                    if "length" in note:
                        yield note["offset"], note["length"], name

    def _tile(self, ranges: Iterator[tuple[int, int, str]], evidence: str) -> Iterator[dict]:
        _data, _start, size = source_window(self._extraction)
        end = 0
        for offset, length, name in sorted(ranges, key=lambda region: region[0]):
            stop = offset + length if size is None else min(size, offset + length)
            if stop <= max(end, offset):
                continue
            if end < offset:
                yield self._gap(end, offset)
            start = max(offset, end)
            yield {"offset": start, "length": stop - start, "name": name, "kind": "located", "evidence": evidence}
            end = stop
        if size is not None and end < size:
            yield self._gap(end, size)

    @staticmethod
    def _gap(start: int, end: int) -> dict:
        return {
            "offset": start,
            "length": end - start,
            "name": "opaque",
            "kind": "opaque",
            "evidence": "No ELF structure describes these bytes",
        }

    def regions(self, *, decoded: bool = False) -> Iterator[dict]:
        """Tile the file with evidence for located or understood ranges."""
        mapped = self._tile(self._located(), "E4: extent from ELF headers")
        if not decoded:
            yield from mapped
            return
        # Understood structures take precedence over overlapping opaque ranges.
        # Clip the latter to the gaps so every byte appears exactly once.
        named = next(mapped, None)
        end = 0
        for region in self._tile(self._understood(), "E5: supported ELF layout"):
            start = region["offset"]
            end = start + region["length"]
            if region["kind"] == "located":
                yield region
            while named is not None and named["offset"] < end:
                stop = named["offset"] + named["length"]
                overlap_start = max(start, named["offset"])
                if region["kind"] == "opaque" and overlap_start < stop:
                    yield dict(named, offset=overlap_start, length=min(end, stop) - overlap_start, kind="opaque")
                if stop > end:
                    break
                named = next(mapped, None)
        while named is not None:
            start = max(end, named["offset"])
            stop = named["offset"] + named["length"]
            if start < stop:
                yield dict(named, offset=start, length=stop - start, kind="opaque")
            named = next(mapped, None)

    def coverage(self) -> dict:
        return self._coverage(self.regions())

    def decoded_coverage(self) -> dict:
        """Count understood bytes and their opaque complement without loading section contents."""
        counts = self._coverage(self.regions(decoded=True))
        return {"size": counts["size"], "decoded": counts["located"], "opaque": counts["opaque"]}

    @staticmethod
    def _coverage(regions: Iterator[dict]) -> dict:
        located = opaque = 0
        for region in regions:
            if region["kind"] == "located":
                located += region["length"]
            else:
                opaque += region["length"]
        return {"size": located + opaque, "located": located, "opaque": opaque}
