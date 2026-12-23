"""Microsoft PE/COFF image records and file-backed RVA mapping."""

import struct

DOS_MAGIC = b"MZ"
DOS_SIZE = 64
PE_MAGIC = b"PE\0\0"
PE32 = 0x10B
PE32_PLUS = 0x20B
VARIANTS = {PE32: "PE32", PE32_PLUS: "PE32+"}
EXTENSIONS = (".dll", ".exe", ".sys", ".ocx", ".scr", ".efi", ".pyd")
MAX_SECTIONS = 96
RVA_END = 1 << 32
MAX_OFFSET = (1 << 63) - 1

COFF = struct.Struct("<4sHHIIIHH")
COFF_FIELDS = (
    "signature",
    "machine",
    "section_count",
    "timestamp",
    "symbol_table_offset",
    "symbol_count",
    "optional_size",
    "characteristics",
)
MACHINES = {
    0x14C: "x86",
    0x1C0: "ARM",
    0x1C4: "ARMNT",
    0x8664: "x86-64",
    0xAA64: "ARM64",
    0xA641: "ARM64EC",
    0xA64E: "ARM64X",
    0x200: "IA64",
}

OPTIONAL_STANDARD = struct.Struct("<HBB5I")
STANDARD_FIELDS = (
    "magic",
    "linker_major",
    "linker_minor",
    "code_size",
    "initialized_data_size",
    "uninitialized_data_size",
    "entry_rva",
    "base_of_code",
)
OPTIONAL_WINDOWS = struct.Struct("<2I6H4I2H")
WINDOWS_FIELDS = (
    "section_alignment",
    "file_alignment",
    "os_major",
    "os_minor",
    "image_major",
    "image_minor",
    "subsystem_major",
    "subsystem_minor",
    "win32_version",
    "image_size",
    "headers_size",
    "checksum",
    "subsystem",
    "dll_characteristics",
)
OPTIONAL_TAIL = {PE32: struct.Struct("<6I"), PE32_PLUS: struct.Struct("<4Q2I")}
TAIL_FIELDS = ("stack_reserve", "stack_commit", "heap_reserve", "heap_commit", "loader_flags", "directory_count")
DIRECTORY = struct.Struct("<II")
DIRECTORIES = (
    "export",
    "import",
    "resource",
    "exception",
    "certificate",
    "base relocation",
    "debug",
    "architecture",
    "global pointer",
    "TLS",
    "load configuration",
    "bound import",
    "import address",
    "delay import",
    "CLR",
    "reserved",
)
CERTIFICATE = 4

SECTION = struct.Struct("<8s6I2HI")
SECTION_FIELDS = (
    "name_raw",
    "virtual_size",
    "rva",
    "raw_size",
    "raw_offset",
    "relocations_offset",
    "line_numbers_offset",
    "relocation_count",
    "line_number_count",
    "characteristics",
)

EXPORT = struct.Struct("<IIHH7I")
EXPORT_FIELDS = (
    "characteristics",
    "timestamp",
    "major",
    "minor",
    "name_rva",
    "ordinal_base",
    "address_count",
    "name_count",
    "addresses_rva",
    "names_rva",
    "ordinals_rva",
)


def optional_size(magic):
    return 72 + OPTIONAL_TAIL[magic].size


def optional_fields(raw, magic):
    result = dict(zip(STANDARD_FIELDS, OPTIONAL_STANDARD.unpack_from(raw)))
    if magic == PE32:
        result["base_of_data"], result["image_base"] = struct.unpack_from("<II", raw, 24)
    else:
        (result["image_base"],) = struct.unpack_from("<Q", raw, 24)
    result.update(zip(WINDOWS_FIELDS, OPTIONAL_WINDOWS.unpack_from(raw, 32)))
    result.update(zip(TAIL_FIELDS, OPTIONAL_TAIL[magic].unpack_from(raw, 72)))
    return result


def section_fields(raw, index):
    result = dict(zip(SECTION_FIELDS, SECTION.unpack(raw)))
    result.update(index=index, name=result["name_raw"].rstrip(b"\0").decode("utf-8", errors="backslashreplace"))
    return result


def virtual_length(section):
    return section["virtual_size"] or section["raw_size"]


def rva_range(value, rva, length=1):
    """Return (file offset, available bytes, section index) for one mapped range."""
    if rva < 0 or length < 1 or rva + length > RVA_END:
        return None
    header_size = value["optional"]["headers_size"]
    if rva < header_size:
        remaining = header_size - rva
        return (rva, remaining, None) if length <= remaining else None
    for section in value["sections"]:
        delta = rva - section["rva"]
        remaining = min(section["raw_size"], virtual_length(section)) - delta
        if delta >= 0 and length <= remaining:
            return section["raw_offset"] + delta, remaining, section["index"]
    return None
