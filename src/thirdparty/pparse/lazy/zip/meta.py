#!/usr/bin/env python3

import logging
import struct
from typing import List, Optional

log = logging.getLogger(__name__)


class Zip:
    SIGNATURE: bytes = b"PK\x03\x04"
    DIR_SIG: bytes = b"PK\x05\x06"
    DATA_DESC_SIG: bytes = b"PK\x07\x08"
    LOCAL_FILE_HEADER: bytes = b"PK\x01\x02"

    ZIP64_EOCD_SIG: bytes = b"PK\x06\x06"

    HEADER_LEN: int = 26
    FOOTER_LEN: int = 16
    FOOTER64_LEN: int = 24  # data descriptor of a zip64 entry: 8-byte sizes

    ZIP64_EXTRA_ID: int = 0x0001
    ZIP64_MARKER: int = 0xFFFFFFFF


def zip64_extra_values(extra: bytes) -> Optional[List[int]]:
    """The 8-byte values of the zip64 extended information extra field (id 0x0001), or ``None``.

    The values appear in the order original size, compressed size, local header
    offset (disk number is not supported), but only for the fields whose 32-bit
    header value is ``0xFFFFFFFF`` (a local header written to spec has both sizes).
    """
    pos = 0
    while pos + 4 <= len(extra):
        tag, length = struct.unpack_from("<HH", extra, pos)
        if tag == Zip.ZIP64_EXTRA_ID:
            body = extra[pos + 4 : pos + 4 + length]
            return [struct.unpack_from("<Q", body, i)[0] for i in range(0, len(body) - len(body) % 8, 8)]
        pos += 4 + length
    return None
