"""Verified operator-specific Node slot 8 layouts. See FORMAT-rknn.md."""

from thirdparty.pparse.lib import UnsupportedFormatException


OPS_WITH_ATTRIBUTES = {b"Conv", b"Transpose", b"exSoftmax13", b"Concat", b"Split", b"AveragePool", b"MaxPool"}


def operator_attributes(read, pointer, table_end, op_type):
    """Return typed fields and validated ranges through the bounded model reader."""

    def target(offset):
        distance = read(offset, "I")
        if distance < 4:
            raise UnsupportedFormatException("Invalid RKNN attribute reference")
        return offset + distance

    table = target(pointer)
    vtable = table - read(table, "i")
    size = read(vtable, "H")
    width = read(vtable + 2, "H")
    if (
        table < table_end
        or not 4 <= size <= 32
        or size % 2
        or not 4 <= width <= 64
        or (vtable < table + width and table < vtable + size)
    ):
        raise UnsupportedFormatException("Invalid RKNN operator attribute table")
    read(table + width - 1, "B")
    read(vtable + size - 1, "B")
    spans = [[pointer, pointer + 4], [table, table + 4], [vtable, vtable + size]]

    def slot(index):
        if 4 + index * 2 >= size:
            return None
        offset = read(vtable + 4 + index * 2, "H")
        if not offset:
            return None
        if not 4 <= offset <= width - 4:
            raise UnsupportedFormatException("RKNN operator attribute slot outside table")
        pos = table + offset
        spans.append([pos, pos + 4])
        return pos

    def array(index, counts):
        pos = slot(index)
        if pos is None:
            return None
        start = target(pos)
        count = read(start, "I")
        if count not in counts or start < table + width:
            raise UnsupportedFormatException("Invalid RKNN operator attribute vector")
        result = [read(start + 4 + i * 4, "i") for i in range(count)]
        spans.append([start, start + 4 + 4 * count])
        return result

    def scalar(index):
        pos = slot(index)
        return read(pos, "i") if pos is not None else None

    def auto_pad(result):
        pos = slot(0)
        if pos is not None:
            start = target(pos)
            count = read(start, "I")
            if not 0 < count <= 16 or start < table + width or read(start + 4 + count, "B"):
                raise UnsupportedFormatException("Invalid RKNN auto_pad string")
            mode = bytes(read(start + 4 + i, "B") for i in range(count))
            if mode in (b"NOTSET", b"SAME_UPPER", b"SAME_LOWER", b"VALID"):
                result["auto_pad"] = mode.decode("ascii")
                spans.append([start, start + 5 + count])

    result = {}
    if op_type == b"Conv":
        auto_pad(result)
        for index, key, count in ((1, "dilations", 2), (3, "kernel_shape", 2), (4, "pads", 4), (5, "strides", 2)):
            values = array(index, (count,))
            if values is not None:
                result[key] = values
    elif op_type == b"Transpose":
        perm = array(0, range(1, 17))
        if perm is not None and sorted(perm) == list(range(len(perm))):
            result["perm"] = perm
    elif op_type in (b"exSoftmax13", b"Concat", b"Split"):
        axis = scalar(0)
        if axis is not None and -64 <= axis < 64:
            result["axis"] = axis
        elif op_type == b"Concat" and size == width == 4:
            result["axis"] = 0
        if op_type == b"Split":
            sizes = array(1, range(1, 1025))
            if sizes is not None and all(size >= 0 for size in sizes):
                result["split"] = sizes
    elif op_type in (b"AveragePool", b"MaxPool"):
        auto_pad(result)
        stride = 5 if op_type == b"AveragePool" else 6
        if op_type == b"MaxPool":
            dilations = array(2, (2,))
            if dilations is not None:
                result["dilations"] = dilations
        for index, key, count in ((3, "kernel_shape", 2), (4, "pads", 4), (stride, "strides", 2)):
            values = array(index, (count,))
            if values is not None:
                result[key] = values
        if "kernel_shape" in result and "strides" in result:
            flags = [(1, "ceil_mode")]
            if op_type == b"AveragePool":
                flags.append((2, "count_include_pad"))
            for index, key in flags:
                flag = scalar(index)
                if flag is None or flag in (0, 1):
                    result[key] = flag or 0
    return result, spans
