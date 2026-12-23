"""Read PE section and export metadata and open bounded file slices."""

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.pe import meta
from thirdparty.pparse.lib.derive import source_window
from thirdparty.pparse.view.base import View


class Pe(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.pe"
    RESULT_KEY = "pe"
    DEFAULT_NAME = "unnamed.dll"

    def _value(self):
        return self.root_node()._value

    @property
    def metadata(self):
        value = self._value()
        coff = value.get("coff", {})
        optional = value.get("optional", {})
        directory = value.get("export_directory") or {}
        return dict(
            format=optional.get("format"),
            machine=coff.get("machine_name"),
            timestamp=coff.get("timestamp"),
            linker_version=[optional["linker_major"], optional["linker_minor"]] if optional else None,
            image_name=directory.get("name"),
        )

    def sections(self):
        return self._value().get("sections", [])

    def section(self, name):
        return next((item for item in self.sections() if item["name"] == name), None)

    def exports(self):
        return (item for item in self._value().get("exports", ()) if item["kind"] != "hole")

    def export(self, symbol):
        """Find one unambiguous export by name or numeric ordinal."""
        if isinstance(symbol, int):
            return next((item for item in self.exports() if item["ordinal"] == symbol), None)
        matches = [item for item in self.exports() if symbol in item["names"]]
        return matches[0] if len(matches) == 1 else None

    def regions(self):
        return iter(self._value().get("regions", ()))

    def coverage(self):
        return self._value().get("coverage", {})

    def _reader(self, offset, length):
        data, start, size = source_window(self._extraction)
        if 0 <= offset and 0 < length and (size is None or offset + length <= size):
            return pparse.Range(data.open(start + offset), length)
        return None

    def section_reader(self, name):
        """Open the entire raw section, including any file alignment bytes."""
        item = self.section(name)
        if item is None or not self._value().get("headers_mapped"):
            return None
        return self._reader(item["raw_offset"], item["raw_size"])

    def rva_reader(self, rva, length=None):
        """Open a file-backed RVA range contained in one mapping."""
        value = self._value()
        if not value.get("headers_mapped") or (length is not None and length < 1):
            return None
        span = meta.rva_range(value, rva, 1 if length is None else length)
        if span is None:
            return None
        offset, available, _ = span
        return self._reader(offset, available if length is None else length)

    def export_reader(self, symbol, length=None):
        """Open local export bytes within the mapped backing range.

        PE exports carry an address. Supply a verified length to narrow the
        range to an object within the section.
        """
        item = self.export(symbol)
        if item is None or item["kind"] != "local":
            return None
        return self.rva_reader(item["rva"], length)
