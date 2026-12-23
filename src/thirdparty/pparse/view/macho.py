"""Inspect sections, universal members and native symbols without loading code."""

from itertools import chain

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import source_window
from thirdparty.pparse.view.base import View


class MachO(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.macho"
    RESULT_KEY = "macho"
    DEFAULT_NAME = "unnamed.macho"

    def _value(self):
        return self.root_node()._value

    def sections(self):
        return self._value().get("sections", [])

    def section(self, name, segment=None):
        matches = [
            section
            for section in self.sections()
            if section["name"] == name and (segment is None or section["segment"] == segment)
        ]
        return matches[0] if len(matches) == 1 else None

    def architectures(self):
        return self._value().get("architectures", [])

    def slice(self, index):
        """Open a universal member by its zero-based architecture table index."""
        arch = self.architectures()[index]
        name = arch.get("extraction")
        child = next((item for item in self._extraction.children() if item.name() == name), None)
        if child is None:
            return None
        result = child.results().get(self.RESULT_KEY)
        if result is None:
            factory = pparse.default_registry().parser(self.PARSER_MODULE)
            result = factory()(child, self.RESULT_KEY).new_result_root()
        obj = MachO(extraction=child, tolerant=self.tolerant)
        try:
            result.load()
        except pparse.EndOfDataException as error:
            obj._record(error)
        except pparse.UnsupportedFormatException as error:
            if not self.tolerant:
                raise
            obj._record(error)
        return obj

    @property
    def metadata(self):
        return self._value().get("metadata", {})

    def symbols(self):
        return iter(self._value().get("symbols", ()))

    def exports(self):
        return iter(self._value().get("exports", ()))

    def symbol(self, name):
        """Find an unambiguous bound for a name as spelled in Mach-O."""
        exports = self.exports() if self._value().get("exports_complete") else ()
        match = None
        for item in chain(self.symbols(), exports):
            if item["name"] != name or item["file_offset"] is None:
                continue
            if match is not None and item["file_offset"] != match["file_offset"]:
                return None
            if match is None or item["max_length"] < match["max_length"]:
                match = item
        return match

    def coverage(self):
        return self._value().get("coverage", {})

    def regions(self):
        return iter(self._value().get("regions", ()))

    def _reader(self, offset, length):
        data, start, size = source_window(self._extraction)
        if offset >= 0 and length > 0 and (size is None or offset + length <= size):
            return pparse.Range(data.open(start + offset), length)
        return None

    def region_reader(self, region):
        return self._reader(region["offset"], region["length"])

    def section_reader(self, name, segment=None):
        section = self.section(name, segment)
        if section is None or not section["file_backed"]:
            return None
        return self._reader(section["offset"], section["size"])

    def symbol_reader(self, name, length=None):
        """Open a symbol's bytes up to the end of its file-backed section."""
        symbol = self.symbol(name)
        if symbol is None:
            return None
        maximum = symbol["max_length"]
        length = maximum if length is None else length
        if not 0 < length <= maximum:
            return None
        return self._reader(symbol["file_offset"], length)
