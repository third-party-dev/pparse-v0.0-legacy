"""Small independent Mach-O test images assembled with struct."""

import struct

BLOB = struct.pack("<Q", 4) + b"TEST"
NAME = "___tvm_dev_mblob"
DATA = 0x200
VM = 0x10000000
EXPORT_OFFSET = 0x300
SYMBOL_OFFSET = 0x380
STRINGS_OFFSET = 0x3C0


def uleb(value):
    encoded = bytearray()
    while value >= 128:
        encoded.append((value & 0x7F) | 0x80)
        value >>= 7
    encoded.append(value)
    return bytes(encoded)


def trie(*entries):
    root_size = 2 + sum(len(name) + 2 for name, _ in entries)
    root, nodes = bytearray((0, len(entries))), bytearray()
    for name, terminal in entries:
        offset = root_size + len(nodes)
        assert offset < 128
        root.extend(name + b"\0" + uleb(offset))
        nodes.extend(uleb(len(terminal)) + terminal + b"\0")
    return bytes(root + nodes)


def thin(bits=64, order="<", *, symtab=True, export_data=None, cpu=None):
    wide = bits == 64
    if cpu is None:
        cpu = 0x1000007 if wide else 7
    pack = lambda fmt, *values: struct.pack(order + fmt, *values)
    segment_size, section_size = (72, 80) if wide else (56, 68)
    commands = [pack("2I", 0x19 if wide else 1, segment_size + 2 * section_size)]
    commands.append(pack("16s4QiiII" if wide else "16s4IiiII", b"__DATA", VM, 0x1000, 0, DATA + len(BLOB), 7, 3, 2, 0))
    for name, address, size, offset, flags in (
        (b"__const", VM + DATA, len(BLOB), DATA, 0),
        (b"__bss", VM + 0x600, 24, 0, 1),
    ):
        command = pack(
            "16s16s2Q8I" if wide else "16s16s9I",
            name,
            b"__DATA",
            address,
            size,
            offset,
            0,
            0,
            0,
            flags,
            0,
            0,
            *([0] if wide else []),
        )
        commands.append(command)
    count = 1
    strings = b"\0" + NAME.encode() + b"\0_zero_fill\0_undefined\0"
    if export_data is None:
        export_data = trie((NAME.encode(), b"\0" + uleb(DATA)), (b"forwarded", b"\x08\x01\0"))
    if symtab:
        commands.append(pack("6I", 2, 24, SYMBOL_OFFSET, 3, STRINGS_OFFSET, len(strings)))
        count += 1
    if export_data:
        commands.append(pack("4I", 0x80000033, 16, EXPORT_OFFSET, len(export_data)))
        count += 1
    body = b"".join(commands)
    header = pack(
        "8I" if wide else "7I",
        0xFEEDFACF if wide else 0xFEEDFACE,
        cpu,
        3,
        6,
        count,
        len(body),
        0,
        *([0] if wide else []),
    )
    raw = bytearray(
        STRINGS_OFFSET + len(strings) if symtab else max(DATA + len(BLOB), EXPORT_OFFSET + len(export_data))
    )
    raw[: len(header) + len(body)] = header + body
    if symtab:
        at = SYMBOL_OFFSET
        for name, flags, section, address in (
            (NAME.encode(), 0x0F, 1, DATA + VM),
            (b"_zero_fill", 0x0F, 2, 0x600 + VM),
            (b"_undefined", 1, 0, 0),
        ):
            encoded = pack("IBBHQ" if wide else "IBBHI", strings.index(name), flags, section, 0, address)
            raw[at : at + len(encoded)] = encoded
            at += len(encoded)
        raw[STRINGS_OFFSET : STRINGS_OFFSET + len(strings)] = strings
    raw[DATA : DATA + len(BLOB)] = BLOB
    raw[EXPORT_OFFSET : EXPORT_OFFSET + len(export_data)] = export_data
    return bytes(raw)


def universal(bits=32):
    first, second = thin(), thin(cpu=0x100000C)
    raw = bytearray(0x800 + len(second))
    struct.pack_into(">2I", raw, 0, 0xCAFEBABE if bits == 32 else 0xCAFEBABF, 2)
    for index, (cpu, offset, data) in enumerate(((0x1000007, 0x400, first), (0x100000C, 0x800, second))):
        if bits == 32:
            struct.pack_into(">5I", raw, 8 + index * 20, cpu, 3, offset, len(data), 10)
        else:
            struct.pack_into(">IIQQII", raw, 8 + index * 32, cpu, 3, offset, len(data), 10, 0)
        raw[offset : offset + len(data)] = data
    return bytes(raw)
