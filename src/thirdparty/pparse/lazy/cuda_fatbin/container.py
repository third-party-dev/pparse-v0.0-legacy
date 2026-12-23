"""Lazy child extractions for CUDA images and host sections."""

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.container import DirectoryExtraction, sample_reader
from thirdparty.pparse.lib.derive import source_window

from . import meta


def discover_section(parent, read, start, length):
    """Carve consecutive, internally tiled bundles within a named host section."""
    data, base, _ = source_window(parent)
    children = {child.name() for child in parent.children()}
    offset, end = start, start + length
    while offset < end:
        size = meta.bundle_length(read, offset, end)
        if size is None:
            return
        name = f"cuda-{offset:x}.fatbin"
        if name not in children:
            pparse.BytesExtraction.child_of(parent, name, pparse.Range(data.open(base + offset), size))
        offset += size


class CudaChildren(pparse.Container):
    """Expose already located CUDA slices without loading them."""

    sample_container = None

    def __init__(self, suffixes):
        self.suffixes = suffixes

    def entries(self, extraction):
        for child in extraction.children():
            if child.name().endswith(self.suffixes):
                yield self.entry(child)

    @staticmethod
    def entry(child):
        _, _, size = source_window(child)
        name = child.name()
        parts = [name]
        parent = child.source()
        # Scanner-opened files and archive members already carry their full path.
        while parent is not None and not isinstance(parent, DirectoryExtraction):
            part = parent.name()
            parts.append(part or "unnamed")
            if part and "/" in part:
                break
            parent = parent.source()
        return pparse.EntryDesc(name, "/".join(reversed(parts)), size, key=child)

    def sample(self, extraction, entry, head, tail):
        return sample_reader(entry.name, entry.path, entry.key.open(), entry.size, head, tail, self.sample_container)

    def read(self, extraction, entry, max_bytes):
        if entry.size > max_bytes:
            raise ValueError(f"{entry.name} exceeds read limit")
        pparse.memory.admit(entry.size, "read CUDA child")
        return entry.key.open().peek(entry.size)

    def open_entry(self, extraction, entry):
        return entry.key
