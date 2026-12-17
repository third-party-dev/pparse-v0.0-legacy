from __future__ import annotations

from math import prod

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import source_window
from thirdparty.pparse.lazy.zip import configure_pparser as zip_factory
from thirdparty.pparse.lazy.zip.container import EOCD_MIN, MAX_COMMENT, find_eocd

from .meta import MAGIC, MAX_HEADER_SIZE, MAX_OFFSET, VERSIONS, dtype_layout, parse_header


def region(kind, name, offset, length, evidence):
    return {"kind": kind, "name": name, "offset": offset, "length": length, "evidence": evidence}


class NumpyParsingState(pparse.State):
    """Base state for NPY and NPZ."""


class NumpyParsingComplete(NumpyParsingState, pparse.CompleteState):
    """Terminal state."""


class NumpyParsingStart(NumpyParsingState):
    def parse_data(self, node):
        ctx = node.ctx()
        source = ctx.parser().source()
        prefix = ctx.peek_exact(4, "NumPy signature")
        if prefix in (b"PK\x03\x04", b"PK\x05\x06", b"PK\x06\x06"):
            archive = zip_factory()(source, "numpy-zip").make_root_node(parent=node)
            node._value.update(format="npz", zip=archive)
            ctx.queue(archive, required=True)
            ctx._next_state(NumpyParsingArchive)
            return pparse.AGAIN

        magic = ctx.peek_exact(8, "NPY magic and version")
        if magic[:6] != MAGIC:
            raise pparse.UnsupportedFormatException("invalid NPY magic")
        version = tuple(magic[6:])
        if version not in VERSIONS:
            _, _, size = source_window(source)
            ctx.skip(8)
            node._value.update(
                format="npy",
                metadata={"version": version},
                regions=[
                    region(
                        "opaque",
                        "unknown version body",
                        8,
                        None if size is None else size - 8,
                        "no layout for this NPY version",
                    )
                ],
                coverage={"total": size, "known": 8},
            )
            ctx._next_state(NumpyParsingComplete)
            return pparse.ASCEND

        width, _ = VERSIONS[version]
        prefix = ctx.peek_exact(8 + width, "NPY header length")
        length = int.from_bytes(prefix[8:], "little")
        if not 2 <= length <= MAX_HEADER_SIZE:
            raise pparse.UnsupportedFormatException(f"NPY header length outside 2–{MAX_HEADER_SIZE}: {length}")
        ctx.skip(8 + width)
        node._value.update(format="npy", metadata={"version": version}, header_length=length)
        ctx._next_state(NumpyParsingHeader)
        return pparse.AGAIN


class NumpyParsingHeader(NumpyParsingState):
    def parse_data(self, node):
        ctx = node.ctx()
        info = node._value
        _, base, _ = source_window(ctx.parser().source())
        length = info["header_length"]
        raw = bytes(ctx.peek_exact(length, "NPY array header"))
        try:
            header, padding = parse_header(raw, info["metadata"]["version"])
            layout = dtype_layout(header["descr"])
            elements = prod(header["shape"])
            offset = ctx.tell() - base + length
            nbytes = None if layout.itemsize is None else elements * layout.itemsize
            if nbytes is not None and ctx.tell() + length + nbytes > MAX_OFFSET:
                raise ValueError("tensor byte extent exceeds reader limit")
        except ValueError as exc:
            raise pparse.UnsupportedFormatException(f"invalid NPY header: {exc}") from exc

        pad = (
            region(
                "padding", "NPY header spaces", offset - padding - 1, padding, "space fill before the terminal newline"
            )
            if padding
            else None
        )
        if pad is not None:
            pad["fill"] = 32
        info.update(
            header=header,
            header_padding=pad,
            tensor={
                "name": None,
                "type": layout.type,
                "descr": header["descr"],
                "shape": header["shape"],
                "elem_count": elements,
                "itemsize": layout.itemsize,
                "hasobject": layout.hasobject,
                "fortran_order": header["fortran_order"],
                "offset": offset,
                "nbytes": nbytes,
            },
        )
        ctx.skip(length)
        ctx._next_state(NumpyParsingPayload)
        return pparse.AGAIN


class NumpyParsingPayload(NumpyParsingState):
    def parse_data(self, node):
        ctx = node.ctx()
        parser = ctx.parser()
        source = parser.source()
        data, base, size = source_window(source)
        info = node._value
        tensor = info["tensor"]
        offset, nbytes = tensor["offset"], tensor["nbytes"]
        available = None if size is None else max(0, size - offset)
        # A growing source may have a declared range that extends past the bytes
        # supplied so far. A fixed ZIP member's decoded length is already known.
        if not isinstance(data, pparse.DerivedData) and getattr(data, "complete", True) is False:
            buffered = max(0, data.length - base - offset)
            available = buffered if available is None else min(available, buffered)
        pad = info["header_padding"]
        regions = [pad] if pad else []
        known = offset - (pad["length"] if pad else 0)

        short = False
        if tensor["hasobject"]:
            if available is None:
                # A pickle extending to an unknown EOF cannot yet become a bounded child.
                raise ctx.not_enough(1, 0, "end of NPY object payload")
            if available:
                pparse.BytesExtraction.child_of(
                    source, f"{source.name()}/objects.pkl", pparse.Range(data.open(base + offset), available)
                )
                info["pickle_child"] = len(source.children()) - 1
                regions.append(
                    region("embedded", "object-array pickle payload", offset, available, "object dtype in NPY header")
                )
            else:
                short = True
                nbytes = 1
        elif nbytes is None:
            regions.append(region("opaque", "unknown dtype payload", offset, available, "no item size for dtype"))
        elif available is not None and available < nbytes:
            short = True
            known += available
        else:
            tensor["data"] = parser.new_node(
                node, reader=data.open(base + offset), length=nbytes, state=NumpyParsingBytes
            )
            known += nbytes
            if available is not None and available > nbytes:
                regions.append(
                    region(
                        "opaque",
                        "trailing bytes",
                        offset + nbytes,
                        available - nbytes,
                        "past the declared tensor extent",
                    )
                )

        if short:
            regions.append(
                region(
                    "missing",
                    "short array payload",
                    offset + available,
                    nbytes - available,
                    "bytes required by the NPY header",
                )
            )
        info.update(
            regions=regions,
            coverage={
                "total": size,
                "known": known,
                "padding": pad["length"] if pad else 0,
                "embedded": sum(r["length"] for r in regions if r["kind"] == "embedded"),
                "opaque": None if available is None else sum(r["length"] for r in regions if r["kind"] == "opaque"),
            },
        )
        if short:
            raise ctx.not_enough(nbytes, available, "NPY payload")
        ctx._next_state(NumpyParsingComplete)
        return pparse.ASCEND


class NumpyParsingBytes(NumpyParsingState):
    def parse_data(self, node):
        ctx = node.ctx()
        node._value = bytes(ctx.read_exact(ctx.left(), "NPY tensor bytes"))
        ctx.finish(node, advance_parent=False)
        ctx._next_state(NumpyParsingComplete)
        return pparse.ASCEND


class NumpyParsingArchive(NumpyParsingState):
    def parse_data(self, node):
        ctx = node.ctx()
        archive = node._value["zip"]
        entries = archive.value
        if any(not entry.value["fname"].endswith(".npy") for entry in entries):
            raise pparse.UnsupportedFormatException("NPZ archive contains a member without the .npy suffix")
        source = ctx.parser().source()
        data, base, size = source_window(source)
        if size is None:
            raise ctx.not_enough(EOCD_MIN, 0, "NPZ end of central directory")
        tail_size = min(size, EOCD_MIN + MAX_COMMENT)
        tail = bytes(data.open(base + size - tail_size).peek(tail_size))
        end = find_eocd(tail)
        if end is None:
            raise ctx.not_enough(EOCD_MIN, 0, "NPZ end of central directory")
        # The ZIP parsing state reads one signature beyond the local records.
        known = archive.ctx().tell() - base - 4
        regions = [
            region(
                "opaque",
                "ZIP directory and footer",
                known,
                size - known,
                "ZIP parser stops at the first directory signature",
            )
        ]
        node._value.update(regions=regions, coverage={"total": size, "known": known, "opaque": size - known})
        ctx._next_state(NumpyParsingComplete)
        return pparse.ASCEND
