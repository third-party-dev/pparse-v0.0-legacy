"""System V ELF record layouts and constants."""

from __future__ import annotations

from struct import Struct
from typing import Any, Iterable, Optional, Tuple

MAGIC = b"\x7fELF"
IDENT_SIZE = 16
VERSION = 1
TYPES = {0: "NONE", 1: "REL", 2: "EXEC", 3: "DYN", 4: "CORE"}
MACHINES = {
    0: "none",
    2: "SPARC",
    3: "i386",
    8: "MIPS",
    20: "PowerPC",
    21: "PowerPC64",
    22: "s390",
    40: "ARM",
    42: "SuperH",
    43: "SPARC64",
    50: "IA-64",
    62: "x86-64",
    83: "AVR",
    183: "AArch64",
    190: "CUDA",
    224: "AMDGPU",
    243: "RISC-V",
    247: "BPF",
    258: "LoongArch",
}

SHT_NULL, SHT_PROGBITS, SHT_SYMTAB, SHT_STRTAB = 0, 1, 2, 3
SHT_DYNAMIC, SHT_NOTE, SHT_NOBITS, SHT_DYNSYM, SHT_SYMTAB_SHNDX = 6, 7, 8, 11, 18
SECTIONS = dict(
    enumerate(
        (
            "NULL",
            "PROGBITS",
            "SYMTAB",
            "STRTAB",
            "RELA",
            "HASH",
            "DYNAMIC",
            "NOTE",
            "NOBITS",
            "REL",
            "SHLIB",
            "DYNSYM",
            "12",
            "13",
            "INIT_ARRAY",
            "FINI_ARRAY",
            "PREINIT_ARRAY",
            "GROUP",
            "SYMTAB_SHNDX",
            "RELR",
        )
    )
)
SECTIONS.update(
    {
        0x6FFFFFF6: "GNU_HASH",
        0x6FFFFFFD: "GNU_VERDEF",
        0x6FFFFFFE: "GNU_VERNEED",
        0x6FFFFFFF: "GNU_VERSYM",
    }
)
PT_LOAD, PT_DYNAMIC, PT_INTERP, PT_NOTE, PT_TLS = 1, 2, 3, 4, 7
SEGMENTS = dict(enumerate(("NULL", "LOAD", "DYNAMIC", "INTERP", "NOTE", "SHLIB", "PHDR", "TLS")))
SEGMENTS.update(
    {
        0x6474E550: "GNU_EH_FRAME",
        0x6474E551: "GNU_STACK",
        0x6474E552: "GNU_RELRO",
        0x6474E553: "GNU_PROPERTY",
    }
)
SHN_LORESERVE, SHN_XINDEX, PN_XNUM = 0xFF00, 0xFFFF, 0xFFFF
SHF_TLS, SHF_COMPRESSED = 0x400, 0x800
DT_NULL, DT_NEEDED, DT_HASH, DT_STRTAB, DT_SYMTAB = 0, 1, 4, 5, 6
DT_STRSZ, DT_SYMENT, DT_GNU_HASH = 10, 11, 0x6FFFFEF5
DYNAMIC = dict(
    enumerate(
        (
            "NULL",
            "NEEDED",
            "PLTRELSZ",
            "PLTGOT",
            "HASH",
            "STRTAB",
            "SYMTAB",
            "RELA",
            "RELASZ",
            "RELAENT",
            "STRSZ",
            "SYMENT",
            "INIT",
            "FINI",
            "SONAME",
            "RPATH",
            "SYMBOLIC",
            "REL",
            "RELSZ",
            "RELENT",
            "PLTREL",
            "DEBUG",
            "TEXTREL",
            "JMPREL",
            "BIND_NOW",
            "INIT_ARRAY",
            "FINI_ARRAY",
            "INIT_ARRAYSZ",
            "FINI_ARRAYSZ",
            "RUNPATH",
            "FLAGS",
        )
    )
)
DYNAMIC.update({DT_GNU_HASH: "GNU_HASH", 0x6FFFFFFB: "FLAGS_1"})
STRING_TAGS = {DT_NEEDED, 14, 15, 29}
BINDS = {0: "LOCAL", 1: "GLOBAL", 2: "WEAK", 10: "GNU_UNIQUE"}
SYMBOL_TYPES = dict(enumerate(("NOTYPE", "OBJECT", "FUNC", "SECTION", "FILE", "COMMON", "TLS")))
SYMBOL_TYPES[10] = "GNU_IFUNC"
STT_TLS = 6
VISIBILITIES = dict(enumerate(("DEFAULT", "INTERNAL", "HIDDEN", "PROTECTED")))
GNU_NOTES = {1: "ABI_TAG", 2: "HWCAP", 3: "BUILD_ID", 4: "GOLD_VERSION", 5: "PROPERTY_TYPE_0"}

FORMATS = {
    "header": ("16sHHIIIIIHHHHHH", "16sHHIQQQIHHHHHH"),
    "program_headers": ("IIIIIIII", "IIQQQQQQ"),
    "section_headers": ("IIIIIIIIII", "IIQQQQIIQQ"),
    "symtab": ("IIIBBH", "IBBHQQ"),
    "dynamic": ("iI", "qQ"),
    "compression": ("III", "IIQQ"),
    "note": ("III", "III"),
    "word": ("I", "I"),
    "sysv_hash": ("II", "II"),
    "gnu_hash": ("IIII", "IIII"),
}
LAYOUTS = {
    (bits, order): {kind: Struct(prefix + forms[bits == 64]) for kind, forms in FORMATS.items()}
    for bits in (32, 64)
    for order, prefix in (("little", "<"), ("big", ">"))
}
HEADER_FIELDS = (
    "e_ident",
    "e_type",
    "e_machine",
    "e_version",
    "e_entry",
    "e_phoff",
    "e_shoff",
    "e_flags",
    "e_ehsize",
    "e_phentsize",
    "e_phnum",
    "e_shentsize",
    "e_shnum",
    "e_shstrndx",
)
SECTION_FIELDS = (
    "sh_name",
    "sh_type",
    "sh_flags",
    "sh_addr",
    "sh_offset",
    "sh_size",
    "sh_link",
    "sh_info",
    "sh_addralign",
    "sh_entsize",
)
PROGRAM_FIELDS = ("p_type", "p_offset", "p_vaddr", "p_paddr", "p_filesz", "p_memsz", "p_flags", "p_align")


def encoding(ident: bytes) -> Tuple[int, str]:
    if ident[4] not in (1, 2) or ident[5] not in (1, 2):
        raise ValueError("invalid EI_CLASS or EI_DATA")
    return (32 if ident[4] == 1 else 64), ("little" if ident[5] == 1 else "big")


def header(data: bytes, bits: int, order: str) -> dict[str, Any]:
    out = dict(zip(HEADER_FIELDS, LAYOUTS[bits, order]["header"].unpack_from(data)))
    out.update(
        {
            "class": bits,
            "byteorder": order,
            "type_name": TYPES.get(out["e_type"], str(out["e_type"])),
            "machine_name": MACHINES.get(out["e_machine"], str(out["e_machine"])),
            "os_abi": data[7],
            "abi_version": data[8],
        }
    )
    return out


def version_supported(fields: dict[str, Any]) -> bool:
    return fields["e_ident"][6] == fields["e_version"] == VERSION


def header_problems(fields: dict[str, Any]) -> Iterable[str]:
    layout = LAYOUTS[fields["class"], fields["byteorder"]]
    if not version_supported(fields):
        yield "unsupported ELF version"
    if fields["e_ehsize"] != layout["header"].size:
        yield "unexpected e_ehsize"
    for key, kind in (("e_phentsize", "program_headers"), ("e_shentsize", "section_headers")):
        if 0 < fields[key] < layout[kind].size:
            yield f"{key} is smaller than the record"


def peek_header(data: bytes) -> Optional[dict[str, Any]]:
    if len(data) < 6 or not data.startswith(MAGIC):
        return None
    try:
        bits, order = encoding(data)
    except ValueError:
        return None
    if len(data) < LAYOUTS[bits, order]["header"].size:
        return None
    return header(data, bits, order)


def program(values: tuple, bits: int) -> dict[str, Any]:
    if bits == 64:
        kind, flags, offset, vaddr, paddr, filesz, memsz, align = values
        values = kind, offset, vaddr, paddr, filesz, memsz, flags, align
    out = dict(zip(PROGRAM_FIELDS, values))
    out["type_name"] = SEGMENTS.get(out["p_type"], str(out["p_type"]))
    return out


def section(values: tuple) -> dict[str, Any]:
    out = dict(zip(SECTION_FIELDS, values))
    out["type_name"] = SECTIONS.get(out["sh_type"], str(out["sh_type"]))
    out["name"] = ""
    return out


def symbol(values: tuple, bits: int) -> dict[str, Any]:
    if bits == 32:
        name, value, size, info, other, shndx = values
    else:
        name, info, other, shndx, value, size = values
    return {
        "st_name": name,
        "value": value,
        "size": size,
        "bind": info >> 4,
        "type": info & 15,
        "visibility": other & 3,
        "other": other,
        "shndx": shndx,
        "bind_name": BINDS.get(info >> 4, str(info >> 4)),
        "type_name": SYMBOL_TYPES.get(info & 15, str(info & 15)),
        "visibility_name": VISIBILITIES[other & 3],
    }
