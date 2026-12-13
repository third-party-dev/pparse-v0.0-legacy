"""Small ELF files assembled with struct, independent of the parser."""

from __future__ import annotations

from dataclasses import dataclass
from struct import pack_into
from typing import Optional


@dataclass
class Section:
    name: str
    type: int
    data: bytes = b""
    flags: int = 0
    addr: int = 0
    size: Optional[int] = None
    link: int = 0
    info: int = 0
    entsize: int = 0
    alignment: int = 1


def elf(
    sections=(),
    *,
    bits=64,
    order="little",
    etype=3,
    machine=None,
    segments=(),
    oversized=0,
    extended=False,
    no_sections=False,
    override=None,
):
    """Return (file, section offsets, section-table offset). Segments receive the section offsets."""
    prefix = "<" if order == "little" else ">"
    wide = bits == 64
    eh, ph, sh = (64, 56, 64) if wide else (52, 32, 40)
    stride_ph, stride_sh = ph + oversized, sh + oversized
    data = bytearray(eh + len(segments) * stride_ph)
    items = [Section("", 0), *sections]
    names = bytearray(b"\0")
    name_offsets = [0]
    for item in [*sections, Section(".shstrtab", 3)]:
        name_offsets.append(len(names) if item.name else 0)
        if item.name:
            names.extend(item.name.encode() + b"\0")
    items.append(Section(".shstrtab", 3, bytes(names)))
    offsets = [0]
    for item in items[1:]:
        alignment = max(item.alignment, 1)
        data.extend(bytes((-len(data)) % alignment))
        offsets.append(len(data))
        data.extend(item.data)
    shoff = 0 if no_sections else len(data)
    if not no_sections:
        for index, item in enumerate(items):
            fields = (
                name_offsets[index],
                item.type,
                item.flags,
                item.addr,
                offsets[index],
                len(item.data) if item.size is None else item.size,
                item.link,
                item.info,
                item.alignment,
                item.entsize,
            )
            if index == 0 and extended:
                fields = (0, 0, 0, 0, 0, len(items), len(items) - 1, len(segments), 0, 0)
            data.extend(_pack(prefix, "IIQQQQIIQQ" if wide else "IIIIIIIIII", *fields))
            data.extend(b"?" * oversized)
    for index, segment in enumerate(segments):
        ptype, offset, vaddr, paddr, filesz, memsz, flags, align = segment(offsets, len(data))
        fields = (
            (ptype, flags, offset, vaddr, paddr, filesz, memsz, align)
            if wide
            else (
                ptype,
                offset,
                vaddr,
                paddr,
                filesz,
                memsz,
                flags,
                align,
            )
        )
        pack_into(prefix + ("IIQQQQQQ" if wide else "IIIIIIII"), data, eh + index * stride_ph, *fields)
    ident = b"\x7fELF" + bytes((2 if wide else 1, 1 if order == "little" else 2, 1)) + bytes(9)
    header = dict(
        e_type=etype,
        e_machine=(62 if wide else 3) if machine is None else machine,
        e_version=1,
        e_entry=0,
        e_phoff=eh if segments else 0,
        e_shoff=shoff,
        e_flags=0,
        e_ehsize=eh,
        e_phentsize=stride_ph if segments else 0,
        e_phnum=0xFFFF if extended and segments else len(segments),
        e_shentsize=0 if no_sections else stride_sh,
        e_shnum=0 if extended or no_sections else len(items),
        e_shstrndx=0 if no_sections else (0xFFFF if extended else len(items) - 1),
    )
    header.update(override or {})
    pack_into(prefix + ("16sHHIQQQIHHHHHH" if wide else "16sHHIIIIIHHHHHH"), data, 0, ident, *header.values())
    return bytes(data), offsets, shoff


def _pack(prefix, fmt, *fields):
    from struct import pack

    return pack(prefix + fmt, *fields)


BLOB = b"\x05\0\0\0\0\0\0\0hello"
BLOB_NAME = "__tvm_dev_mblob"


def sample(*, bits=64, order="little", etype=3, oversized=0, extended=False, extended_index=False, count=5):
    prefix = "<" if order == "little" else ">"
    wide = bits == 64
    strings = b"\0" + BLOB_NAME.encode() + b"\0undef\0abs\0common\0producer.so\0libc.so\0$ORIGIN\0"
    base = 0 if etype == 1 else 0x2000

    def sym(name, value, size, info, ndx):
        if wide:
            return _pack(prefix, "IBBHQQ", name, info, 0, ndx, value, size)
        return _pack(prefix, "IIIBBH", name, value, size, info, 0, ndx)

    entries = [
        sym(0, 0, 0, 0, 0),
        sym(1, base + 1, len(BLOB), 0x11, 0xFFFF if extended_index else 1),
        sym(strings.index(b"undef"), 0, 0, 0x12, 0),
        sym(strings.index(b"abs"), 7, 0, 1, 0xFFF1),
        sym(strings.index(b"common"), 8, 1, 0x15, 0xFFF2),
    ]
    symtab = b"".join(entries) + entries[1] * (count - len(entries))
    dynamic = b"".join(
        _pack(prefix, "qQ" if wide else "iI", tag, offset)
        for tag, offset in (
            (14, strings.index(b"producer.so")),
            (1, strings.index(b"libc.so")),
            (29, strings.index(b"$ORIGIN")),
            (0, 0),
        )
    )
    note = _pack(prefix, "III", 4, 3, 3) + b"GNU\0\xde\xad\xbe\0"
    property_note = _pack(prefix, "III", 4, 1, 5) + b"GNU\0a" + bytes(7)
    chdr = _pack(prefix, "IIQQ" if wide else "III", *((1, 0, 800, 1) if wide else (1, 800, 1)))
    table_type = 2 if etype == 1 else 11
    table_name = ".symtab" if etype == 1 else ".dynsym"
    sections = [
        Section(".rodata", 1, b"!" + BLOB, flags=2, addr=base),
        Section(".bss", 8, size=12),
        Section(".strtab", 3, strings),
        Section(table_name, table_type, symtab, link=3, entsize=24 if wide else 16),
        Section(".dynamic", 6, dynamic, link=3, entsize=16 if wide else 8),
        Section(".note.gnu.build-id", 7, note, alignment=4),
        Section(".note.gnu.property", 7, property_note, alignment=8),
        Section(".comment", 1, b"\0fixture compiler\0fixture linker\0"),
        Section(".debug_info", 1, chdr + b"data", flags=0x800),
        Section(".interp", 1, b"/test/ld.so\0"),
    ]
    if extended_index:
        indices = [0, 1, 0, 0, 0] + [1] * (count - len(entries))
        sections.append(Section(".symtab_shndx", 18, _pack(prefix, "I" * count, *indices), link=4, entsize=4))
    segments = (
        []
        if etype == 1
        else [
            lambda at, end: (1, at[1], base, base, len(sections[0].data), len(sections[0].data) + 12, 4, 1),
            lambda at, end: (3, at[10], 0, 0, len(sections[9].data), len(sections[9].data), 4, 1),
        ]
    )
    return elf(
        sections,
        bits=bits,
        order=order,
        etype=etype,
        oversized=oversized,
        extended=extended,
        segments=segments,
    )


def sectionless(*, gnu=True, malformed=False):
    """A sectionless ET_DYN with a single file-backed PT_LOAD."""
    base = 0x400000
    symbol_at = 64 + 2 * 56 + len(BLOB)
    symtab = bytes(24) + _pack("<", "IBBHQQ", 1, 0x11, 0, 1, base + symbol_at - len(BLOB), len(BLOB))
    strings_at = symbol_at + len(symtab)
    strings = b"\0" + BLOB_NAME.encode() + b"\0"
    hash_at = strings_at + len(strings)
    if gnu:
        hashed = _pack("<", "IIIIQII", 1, 1, 1, 0, 0, 1, 0 if malformed else 1)
    else:
        hashed = _pack("<", "IIIII", 1, 0xFFFFFFFF if malformed else 2, 1, 0, 0)
    tags = [
        (5, base + strings_at),
        (10, len(strings)),
        (6, base + symbol_at),
        (11, 24),
        (0x6FFFFEF5 if gnu else 4, base + hash_at),
        (0, 0),
    ]
    dynamic = b"".join(_pack("<", "qQ", *tag) for tag in tags)

    def load(at, end):
        # End the mapping at the hash table, so a malformed chain has no terminator.
        size = at[5]
        return 1, 0, base, base, size, size, 4, 1

    def dyn(at, end):
        return 2, at[5], base + at[5], base + at[5], len(dynamic), len(dynamic), 4, 1

    return elf(
        [Section("", 1, data) for data in (BLOB, symtab, strings, hashed, dynamic)],
        no_sections=True,
        segments=(load, dyn),
    )[0]
