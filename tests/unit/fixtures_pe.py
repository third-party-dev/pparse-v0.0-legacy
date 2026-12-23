"""Small PE32 / PE32+ fixtures built with struct."""

import struct

PE = 0x80
HEADERS = 0x200
DATA = 0x200
EDATA = 0x280
DATA_RVA = 0x1000
EDATA_RVA = 0x2000
BSS_RVA = 0x3000
BLOB = struct.pack("<Q", 4) + b"TEST"


def image(bits=64):
    data = bytearray(0x380)
    data[:2] = b"MZ"
    struct.pack_into("<I", data, 60, PE)
    wide = bits == 64
    optional_size = 240 if wide else 224
    struct.pack_into(
        "<4sHHIIIHH", data, PE, b"PE\0\0", 0x8664 if wide else 0x14C, 3, 0x12345678, 0, 0, optional_size, 0x2002
    )
    opt = PE + 24
    struct.pack_into("<HBB", data, opt, 0x20B if wide else 0x10B, 2, 46)
    if wide:
        struct.pack_into("<Q", data, opt + 24, 0x180000000)
    else:
        struct.pack_into("<II", data, opt + 24, DATA_RVA, 0x10000000)
    struct.pack_into("<II", data, opt + 32, 0x1000, 0x80)
    struct.pack_into("<II", data, opt + 56, 0x4000, HEADERS)
    directories = opt + (112 if wide else 96)
    struct.pack_into("<III", data, directories - 4, 16, EDATA_RVA, 0x80)

    table = opt + optional_size
    struct.pack_into("<8sIIII", data, table, b".data", 0x18, DATA_RVA, 0x80, DATA)
    struct.pack_into("<8sIIII", data, table + 40, b".edata", 0x100, EDATA_RVA, 0x100, EDATA)
    struct.pack_into("<8sIIII", data, table + 80, b".bss", 0x100, BSS_RVA, 0, 0)
    data[DATA + 4 : DATA + 4 + len(BLOB)] = BLOB

    struct.pack_into(
        "<IIHH7I",
        data,
        EDATA,
        0,
        0,
        0,
        0,
        EDATA_RVA + 0x54,
        10,
        5,
        4,
        EDATA_RVA + 0x28,
        EDATA_RVA + 0x3C,
        EDATA_RVA + 0x4C,
    )
    struct.pack_into("<5I", data, EDATA + 0x28, DATA_RVA + 4, EDATA_RVA + 0x70, 0, BSS_RVA, DATA_RVA + 16)
    struct.pack_into("<4I", data, EDATA + 0x3C, EDATA_RVA + 0x60, EDATA_RVA + 0x98, EDATA_RVA + 0xA0, EDATA_RVA + 0xB0)
    struct.pack_into("<4H", data, EDATA + 0x4C, 0, 0, 1, 3)
    for at, value in (
        (0x54, b"fixture.dll"),
        (0x60, b"__tvm_dev_mblob"),
        (0x70, b"KERNEL32.Sleep"),
        (0x98, b"alias"),
        (0xA0, b"forwarded"),
        (0xB0, b"zero_fill"),
    ):
        data[EDATA + at : EDATA + at + len(value)] = value
    return bytes(data)
