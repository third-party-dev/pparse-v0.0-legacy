"""Identification and writer layout constants recorded in FORMAT-nnabla.md."""

import re
import struct

MODULE = "thirdparty.pparse.lazy.nnabla"
ZIP_MAGIC = b"PK\x03\x04"
VERSION_NAME = "nnp_version.txt"
PARAMETER_NAMES = ("parameter.protobuf", "parameter.h5")
TEXT_SUFFIXES = (".nntxt", ".prototxt")
HDF_MAGIC = b"\x89HDF\r\n\x1a\n"
TEXT_NETWORK = re.compile(rb"(?:^|[\r\n}])\s*network\s*:?\s*[{<]")
TEXT_PARAMETER = re.compile(rb"(?:^|[\r\n}])\s*parameter\s*:?\s*[{<]")
VERSION_TEXT = re.compile(rb"\d{1,4}(?:\.\d{1,4}){1,3}")
NNB_HEADER = "II" + "iI" * 5 + "II"
NNB_HEADER_SIZE = struct.calcsize("<" + NNB_HEADER)
NNB_LISTS = ("buffers", "variables", "functions", "inputs", "outputs")
NNB_MAX_ITEMS = 1_000_000
NNB_TYPES = {0: ("F32", 32), 1: ("I16", 16), 2: ("I8", 8), 3: ("SIGN", 1)}


def nnb_header(raw, order):
    values = struct.unpack_from(order + NNB_HEADER, raw)
    version, api = values[:2]
    count, length = values[-2:]
    if version not in (2, 3) or not 0 < api < 5000 or not 1 <= count <= NNB_MAX_ITEMS or length % 4:
        return None
    lists = {name: list(values[2 + i * 2 : 4 + i * 2]) for i, name in enumerate(NNB_LISTS)}
    if any(n < 0 or n > length // 4 or index >= count for n, index in lists.values()):
        return None
    return version, api, count, length, lists


def nnb_order(head, size):
    if len(head) < NNB_HEADER_SIZE:
        return None
    for order in ("<", ">"):
        header = nnb_header(head, order)
        if header is None:
            continue
        _, _, count, length, _ = header
        if size == NNB_HEADER_SIZE + 4 * count + length and len(head) >= NNB_HEADER_SIZE + 4:
            if struct.unpack_from(order + "I", head, NNB_HEADER_SIZE)[0] == 0:
                return order
    return None


def region(kind, name, offset, length, evidence):
    return {"kind": kind, "name": name, "offset": offset, "length": length, "evidence": evidence}
