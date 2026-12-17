"""Wire constants and bounded reads for the ML.NET repository formats."""

import struct

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import source_window

MODULE = "thirdparty.pparse.lazy.mlnet"
MODEL_MAGIC = b"ML\0MODEL"
MODEL_TAIL = b"LEDOM\0LM"
IDV_MAGIC = b"CML\0DVB\0"
IDV_TAIL = IDV_MAGIC[::-1]
HEADER_SIZE = 256
HEADER_FMT = "<8sII6q8sII24s24sqqqI"
IDV_FMT = "<8sQQqqqi"
MAX_RECORDS = 1_000_000
MAX_TEXT = 1 << 20
ZIP_MAGIC = b"PK\x03\x04"
ZIP_ROOTS = {"TransformerChain/Model.key", "Predictor/Model.key", "DataLoaderModel/Model.key"}
EMBEDDED = {"OnnxModel": "model.onnx", "TFModel": "model.GraphDef.pb"}
SCHEMAS = {"Schema", "TrainSchema", "Schema.idv"}


def path_name(name):
    return name.replace("\\", "/")


def region(kind, name, offset, length, evidence):
    return {"kind": kind, "name": name, "offset": offset, "length": length, "evidence": evidence}


def source_reader(node, offset, length):
    """An exact extraction-relative window; leave physical short reads resumable."""
    source = node.ctx().parser().source()
    data, base, size = source_window(source)
    if offset < 0 or length < 0:
        raise pparse.UnsupportedFormatException("negative ML.NET region")
    if size is not None and offset + length > size:
        raise pparse.EndOfDataException(
            "short ML.NET extraction", offset=base + offset, needed=length, available=max(0, size - offset)
        )
    return pparse.Range(data.open(base + offset), length)


class Fields:
    """Read one record on an independent cursor before committing its parsed value."""

    def __init__(self, reader):
        self.reader = reader.dup()

    def tell(self):
        return self.reader.tell()

    def left(self):
        return self.reader.left()

    def take(self, size):
        if size > self.left():
            raise pparse.UnsupportedFormatException("ML.NET field crosses its declared region")
        pparse.memory.admit(size, "ML.NET field")
        data = bytes(self.reader.peek(size))
        if len(data) != size:
            raise pparse.EndOfDataException("short ML.NET field", offset=self.tell(), needed=size, available=len(data))
        self.reader.skip(size)
        return data

    def unpack(self, fmt):
        return struct.unpack("<" + fmt, self.take(struct.calcsize("<" + fmt)))

    def i32(self):
        return self.unpack("i")[0]

    def count(self, width=1, reserve=0):
        count = self.i32()
        if not 0 <= count <= min(MAX_RECORDS, (self.left() - reserve) // width):
            raise pparse.UnsupportedFormatException("ML.NET count exceeds its record bounds")
        return count

    def span(self, size):
        if not 0 <= size <= self.left():
            raise pparse.UnsupportedFormatException("ML.NET byte range crosses its declared region")
        start = self.tell()
        self.reader.skip(size)
        return start, size

    def leb(self):
        value = 0
        for shift in range(0, 35, 7):
            (byte,) = self.unpack("B")
            value |= (byte & 127) << shift
            if byte < 128:
                if value > 0x7FFFFFFF:
                    break
                return value
        raise pparse.UnsupportedFormatException("ML.NET LEB128 value exceeds int32 bounds")

    def text(self):
        size = self.leb()
        if size > MAX_TEXT:
            raise pparse.UnsupportedFormatException("ML.NET text exceeds reader limit")
        return self.take(size).decode("utf-8", errors="replace")


def string_at(node, index, nullable=False):
    strings = node.ctx().parent().value["strings"]
    if nullable and index == -1:
        return None
    if not 0 <= index < len(strings):
        raise pparse.UnsupportedFormatException("ML.NET string index outside table")
    return strings[index]
