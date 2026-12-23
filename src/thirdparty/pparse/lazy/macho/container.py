"""Scanner adapter for bounded thin slices of universal Mach-O files."""

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.container import sample_reader
from thirdparty.pparse.lib.derive import source_window


class MachOContainer(pparse.Container):
    def entries(self, extraction):
        for child in extraction.children():
            path = child.name()
            if path.startswith(f"{extraction.name()}/slice-"):
                _, _, length = source_window(child)
                yield pparse.EntryDesc(path.rsplit("/", 1)[-1], path, length, key=child)

    def sample(self, extraction, entry, head, tail):
        return sample_reader(entry.name, entry.path, entry.key.open(), entry.size, head, tail, "macho")

    def read(self, extraction, entry, max_bytes):
        if entry.size > max_bytes:
            raise ValueError(f"{entry.path} exceeds read limit")
        pparse.memory.admit(entry.size, "read Mach-O slice")
        return entry.key.open().peek(entry.size)

    def open_entry(self, extraction, entry):
        return entry.key
