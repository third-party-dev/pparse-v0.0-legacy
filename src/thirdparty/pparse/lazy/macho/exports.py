"""Bounded decoding of one dyld export trie node."""

import thirdparty.pparse.lib as pparse

from .meta import STRING_LIMIT


def _uleb(read, offset, limit):
    value = 0
    for index in range(min(10, limit - offset)):
        byte = read(offset + index, 1)[0]
        value |= (byte & 0x7F) << (index * 7)
        if byte < 0x80 and value < 1 << 64:
            return value, offset + index + 1
    raise pparse.UnsupportedFormatException("Invalid Mach-O export trie ULEB128")


def _string(read, offset, end):
    limit = min(end, offset + STRING_LIMIT)
    cursor = offset
    pieces = []
    while cursor < limit:
        chunk = read(cursor, min(64, limit - cursor))
        stop = chunk.find(b"\0")
        if stop >= 0:
            pieces.append(chunk[:stop])
            return b"".join(pieces), cursor + stop + 1
        pieces.append(chunk)
        cursor += len(chunk)
    raise pparse.UnsupportedFormatException("Unterminated Mach-O export trie string")


def _terminal(read, start, stop):
    flags, pos = _uleb(read, start, stop)
    result = {"flags": flags, "kind": "unknown"}
    if flags & ~0x1F:
        return result
    value, pos = _uleb(read, pos, stop)
    if flags & 0x08:
        name, pos = _string(read, pos, stop)
        result.update(kind="reexport", ordinal=value, import_name=name.decode("utf-8", errors="backslashreplace"))
    elif flags & 0x10:
        resolver, pos = _uleb(read, pos, stop)
        result.update(kind="stub_and_resolver", value=value, resolver=resolver)
    else:
        kind = {0: "regular", 1: "thread_local", 2: "absolute"}.get(flags & 3, "unknown")
        result.update(kind=kind, value=value)
    if pos != stop:
        raise pparse.UnsupportedFormatException("Unrecognized Mach-O export terminal extent")
    return result


def trie_node(read, start, limit, prefix):
    terminal_size, pos = _uleb(read, start, limit)
    end = pos + terminal_size
    if end >= limit:
        raise pparse.UnsupportedFormatException("Mach-O export terminal exceeds trie")
    terminal = _terminal(read, pos, end) if terminal_size else None
    if terminal is not None:
        terminal.update(terminal_offset=pos, terminal_length=terminal_size)
    count = read(end, 1)[0]
    pos = end + 1
    if count * 3 > limit - pos:
        raise pparse.UnsupportedFormatException("Mach-O export child count exceeds trie")
    edges = []
    labels = set()
    for _ in range(count):
        label, pos = _string(read, pos, limit)
        target, pos = _uleb(read, pos, limit)
        if len(prefix) + len(label) > STRING_LIMIT or label[:1] in labels or target >= limit:
            raise pparse.UnsupportedFormatException("Invalid Mach-O export trie edge")
        labels.add(label[:1])
        edges.append([target, prefix + label])
    return terminal, edges, pos
