"""Apple Mach-O file records. See docs/formats/FORMAT-macho.md."""

import struct
from functools import lru_cache

THIN_MAGIC = {
    b"\xce\xfa\xed\xfe": (32, "<"),
    b"\xfe\xed\xfa\xce": (32, ">"),
    b"\xcf\xfa\xed\xfe": (64, "<"),
    b"\xfe\xed\xfa\xcf": (64, ">"),
}
FAT_MAGIC = {b"\xca\xfe\xba\xbe": 32, b"\xca\xfe\xba\xbf": 64}
EXTENSIONS = (".dylib", ".bundle", ".macho")
MAX_END = (1 << 63) - 1
STRING_LIMIT = 4096

CPU_NAMES = {
    6: "m68k",
    7: "i386",
    8: "mips",
    10: "m98k",
    11: "hppa",
    12: "arm",
    13: "m88k",
    14: "sparc",
    15: "i860",
    16: "alpha",
    18: "powerpc",
    0x1000007: "x86_64",
    0x100000C: "arm64",
    0x200000C: "arm64_32",
    0x1000012: "powerpc64",
}
FILE_TYPES = {
    1: "object",
    2: "executable",
    3: "fvmlib",
    4: "core",
    5: "preload",
    6: "dylib",
    7: "dylinker",
    8: "bundle",
    9: "dylib stub",
    10: "dSYM",
    11: "kext",
    12: "fileset",
    13: "GPU executable",
    14: "GPU dylib",
}
LC_SEGMENT = 1
LC_SYMTAB = 2
LC_ID_DYLIB = 0xD
LC_SEGMENT_64 = 0x19
LC_UUID = 0x1B
LC_BUILD_VERSION = 0x32
LC_DYLD_INFO = 0x22
LC_DYLD_INFO_ONLY = 0x80000022
LC_DYLD_EXPORTS_TRIE = 0x80000033

LC_NAMES = {
    LC_SEGMENT: "LC_SEGMENT",
    LC_SEGMENT_64: "LC_SEGMENT_64",
    LC_SYMTAB: "LC_SYMTAB",
    LC_ID_DYLIB: "LC_ID_DYLIB",
    LC_UUID: "LC_UUID",
    LC_BUILD_VERSION: "LC_BUILD_VERSION",
    LC_DYLD_INFO: "LC_DYLD_INFO",
    LC_DYLD_INFO_ONLY: "LC_DYLD_INFO_ONLY",
    LC_DYLD_EXPORTS_TRIE: "LC_DYLD_EXPORTS_TRIE",
    0xB: "LC_DYSYMTAB",
    0x1D: "LC_CODE_SIGNATURE",
    0x80000034: "LC_DYLD_CHAINED_FIXUPS",
}
ZERO_FILL = {0x1, 0xC, 0x12}
N_STAB = 0xE0
N_TYPE = 0x0E
N_SECT = 0x0E

FAT_LAYOUT = {32: struct.Struct(">5I"), 64: struct.Struct(">IIQQII")}
HEADER_FIELDS = ("cpu", "subtype", "file_type", "command_count", "command_size", "flags", "reserved")
SEGMENT_FIELDS = (
    "name_raw",
    "address",
    "vm_size",
    "offset",
    "file_size",
    "max_protection",
    "initial_protection",
    "section_count",
    "flags",
)
SECTION_FIELDS = (
    "name_raw",
    "segment_raw",
    "address",
    "size",
    "offset",
    "alignment",
    "relocation_offset",
    "relocation_count",
    "flags",
    "reserved1",
    "reserved2",
    "reserved3",
)


@lru_cache(maxsize=4)
def layouts(bits, order):
    formats = ("6I", "16s4IiiII", "16s16s9I", "IBBHI") if bits == 32 else ("7I", "16s4QiiII", "16s16s2Q8I", "IBBHQ")
    return tuple(struct.Struct(order + fmt) for fmt in formats)


def fixed_name(raw):
    return raw.split(b"\0", 1)[0].decode("utf-8", errors="backslashreplace")


def architecture(fields):
    cpu, subtype, offset, length, align, *reserved = fields
    return dict(
        cpu=cpu,
        cpu_name=CPU_NAMES.get(cpu),
        subtype=subtype,
        offset=offset,
        length=length,
        alignment=align,
        reserved=reserved[0] if reserved else None,
    )


def fat_extent(arch, table_end):
    offset, length, align = (arch[key] for key in ("offset", "length", "alignment"))
    return (
        table_end <= offset
        and length >= 28
        and offset + length <= MAX_END
        and align <= 63
        and offset % (1 << align) == 0
    )


def section_span(section, address):
    displacement = address - section["address"]
    if section["file_backed"] and 0 <= displacement < section["size"]:
        return section["offset"] + displacement, section["size"] - displacement
    return None
