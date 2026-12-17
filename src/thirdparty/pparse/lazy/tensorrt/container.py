"""Expose independently identified foreign plan sections to the scanner."""

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.container import sample_reader
from thirdparty.pparse.lib.derive import source_window


class TensorRTContainer(pparse.Container):
    def entries(self, extraction):
        for child in extraction.children():
            if child.name().startswith(("NAEL-", "NGNE-")):
                _, _, size = source_window(child)
                path = f"{extraction.name()}/{child.name()}"
                yield pparse.EntryDesc(child.name(), path, size, key=child)

    def sample(self, extraction, entry, head, tail):
        return sample_reader(entry.name, entry.path, entry.key.open(), entry.size, head, tail, "tensorrt")

    def read(self, extraction, entry, max_bytes):
        if entry.size > max_bytes:
            raise ValueError(f"{entry.name} exceeds read limit")
        pparse.memory.admit(entry.size, "read embedded TensorRT section")
        return entry.key.open().peek(entry.size)

    def open_entry(self, extraction, entry):
        return entry.key
