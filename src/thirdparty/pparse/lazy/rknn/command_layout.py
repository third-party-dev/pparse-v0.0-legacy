"""Command references verified for inner RKNN v1/v6 and outer RV1106 0x1004."""

import struct

from thirdparty.pparse.lib import UnsupportedFormatException


TASK_WORDS = struct.Struct("<10I")
COMMAND_WORD = struct.Struct("<HIH")
LEGACY_WORD = struct.Struct("<HHI")
MAX_COMMAND_REFERENCES = 250000
# FORMAT-rknn.md, Inner v1 command sections.
LEGACY_PREFIX = b"".join(LEGACY_WORD.pack(0, register, 14) for register in (0x1004, 0x2004, 0x3004, 0x4004))


def reference_vector(read, read_bytes, charge, field, table_end, legacy):
    """Read the optional v1 command or v6/RV1106 relocation table vector."""

    def target(pos, lower):
        start = pos + read(pos, "I")
        if start < max(pos + 4, lower):
            raise UnsupportedFormatException("Invalid RKNN command reference")
        return start

    def vector(pos, lower, stride):
        start = target(pos, lower)
        count = read(start, "I")
        charge(count)
        data = read_bytes(start + 4, count * stride)
        spans.append([start, start + 4 + len(data)])
        return start + 4, data

    def slot(vtable, vsize, table, tsize, index):
        position = vtable + 4 + 2 * index
        off = read(position, "H") if position < vtable + vsize else 0
        if not 4 <= off <= tsize - 4:
            raise UnsupportedFormatException("Missing RKNN command reference field")
        pos = table + off
        spans.append([pos, pos + 4])
        return pos

    spans = [[field, field + 4]]
    start, pointers = vector(field, table_end, 4)
    end = start + len(pointers)
    rows = []
    for i, (delta,) in enumerate(struct.iter_unpack("<I", pointers)):
        t = start + 4 * i + delta
        if t < end:
            raise UnsupportedFormatException("RKNN command table overlaps reference vector")
        v = t - read(t, "i")
        vsize, tsize = read(v, "H"), read(v + 2, "H")
        if not 6 <= vsize <= 256 or vsize % 2 or not 8 <= tsize <= 256 or (v < t + tsize and t < v + vsize):
            raise UnsupportedFormatException("Invalid RKNN command reference table")
        read_bytes(v, vsize)
        read_bytes(t, tsize)
        spans.extend([[v, v + vsize], [t, t + 4]])
        first = slot(v, vsize, t, tsize, 0)
        if legacy:
            rows.append(read(first, "I"))
            continue
        name_pos = target(first, t + tsize)
        size = read(name_pos, "I")
        if not 0 < size <= 4096:
            raise UnsupportedFormatException("Invalid RKNN relocation name length")
        charge(size)
        raw = read_bytes(name_pos + 4, size + 1)
        if raw[-1] or b"\0" in raw[:-1]:
            raise UnsupportedFormatException("Invalid RKNN relocation name")
        try:
            name = raw[:-1].decode("utf-8")
        except UnicodeDecodeError as error:
            raise UnsupportedFormatException("Invalid RKNN relocation name encoding") from error
        spans.append([name_pos, name_pos + 5 + size])
        _, entries = vector(slot(v, vsize, t, tsize, 1), t + tsize, 8)
        rows.append({"name": name, "references": [list(pair) for pair in struct.iter_unpack("<II", entries)]})
    return rows, spans


def v1_tasks(read_bytes, tensors, sections, references):
    """Resolve the older operator table records to kind-7 register sections."""
    tasks = []
    for operator, indices in enumerate(references):
        for index in indices:
            if not 0 < index < len(tensors):
                continue
            tensor = tensors[index]
            section = tensor.get("section", 0)
            if tensor.get("kind") != 7 or not 0 < section < len(sections) or not sections[section]:
                continue
            offset, size = sections[section]["offset"], sections[section]["length"]
            if size >= len(LEGACY_PREFIX) and size % 8 == 0 and read_bytes(offset, len(LEGACY_PREFIX)) == LEGACY_PREFIX:
                tasks.append(
                    {"operator_index": operator, "tensor": index, "section": section, "offset": offset, "length": size}
                )
    return tasks


def v6_task_sections(tensors, sections):
    """Find a unique graph-local task and command section."""
    selected = {}
    for tensor in tensors:
        identity = tensor.get("kind"), tensor.get("name")
        if identity not in ((9, "regcmd"), (10, "task")):
            continue
        section = tensor.get("section", 0)
        if identity[1] in selected or not 0 < section < len(sections) or not sections[section]:
            return None
        selected[identity[1]] = section
    if len(selected) == 2:
        return selected["task"], selected["regcmd"]
    return None


def v6_tasks(read_bytes, descriptors, commands, operators):
    """Read the bounded descriptor section and corroborate each command span."""
    dstart, dsize = descriptors["offset"], descriptors["length"]
    cstart, csize = commands["offset"], commands["length"]
    if dsize % TASK_WORDS.size or csize % 8 or (dstart < cstart + csize and cstart < dstart + dsize):
        return []
    tasks = []
    ranges = set()
    raw = read_bytes(dstart, dsize)
    for index, words in enumerate(TASK_WORDS.iter_unpack(raw)):
        offset = words[8] | (words[9] << 32)
        length = 8 * words[6]
        end = offset + length
        if words[1] >= operators or length == 0 or offset % 8 or end + 32 > csize:
            return []
        ranges.add((offset, end))
        tasks.append(
            {
                "offset": cstart + offset,
                "length": length,
                "words": list(words),
                "descriptor_offset": dstart + index * TASK_WORDS.size,
            }
        )
    previous_end = 0
    for start, end in sorted(ranges):
        if start < previous_end:
            return []
        # The PC trailer starts after register_count. Its last three register/tag pairs are stable.
        footer = COMMAND_WORD.iter_unpack(read_bytes(cstart + end + 8, 24))
        if tuple((reg, tag) for reg, _, tag in footer) != ((0x14, 0x101), (0, 0x41), (8, 0x81)):
            return []
        previous_end = end + 32
    return tasks
