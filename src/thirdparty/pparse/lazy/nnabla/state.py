"""NNabla archive and companion states. The generic child states parse each member."""

from pathlib import Path

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.hdf5 import configure_pparser as hdf5
from thirdparty.pparse.lazy.protobuf_text import configure_pparser as protobuf_text
from thirdparty.pparse.lazy.zip import configure_pparser as zip_parser
from thirdparty.pparse.lib.derive import source_window
from thirdparty.pparse.lib.identify import ProbeInput
from thirdparty.pparse.lazy.zip.container import EOCD_MIN, MAX_COMMENT, find_eocd

from .binary import configure_binary
from .meta import HDF_MAGIC, PARAMETER_NAMES, TEXT_SUFFIXES, VERSION_NAME, VERSION_TEXT, ZIP_MAGIC, region


class NnablaParsingState(pparse.State):
    """Common base for NNabla states."""


class NnablaComplete(NnablaParsingState, pparse.CompleteState):
    """Terminal state."""


class NnablaStart(NnablaParsingState):
    def parse_data(self, node):
        from . import probe
        from .nnb import NnbHeader

        ctx = node.ctx()
        parser = ctx.parser()
        source = parser.source()
        _, _, size = source_window(source)
        filename = source.anchor().name() if isinstance(source, pparse.GroupExtraction) else source.name()
        encoding = parser.encoding
        if encoding is None:
            name = (filename or "").lower()
            if name.endswith(".nnp"):
                encoding = "nnp"
            elif name.endswith(".nnb"):
                encoding = "nnb"
            elif name.endswith(TEXT_SUFFIXES):
                encoding = "text"
            elif name.endswith(".protobuf"):
                encoding = "binary"
            elif name.endswith(".h5"):
                encoding = "hdf5"
            else:
                prefix = bytes(ctx.peek_exact(4, "NNabla file prefix"))
                if prefix == ZIP_MAGIC:
                    encoding = "nnp"
                elif any(int.from_bytes(prefix, order) in (2, 3) for order in ("little", "big")):
                    encoding = "nnb"
                else:
                    match = probe(ProbeInput(filename or "", filename or "", size, bytes(ctx.peek(4096))))
                    if match is None:
                        raise pparse.UnsupportedFormatException("unrecognized NNabla file")
                    encoding = match.options.get("encoding")

        if encoding == "nnb":
            ctx._next_state(NnbHeader)
            return pparse.AGAIN

        node._value.update(format=encoding, metadata={}, documents=[], regions=[], entry_index=0)
        if encoding == "nnp":
            if ctx.peek_exact(4, "NNP ZIP signature") != ZIP_MAGIC:
                raise pparse.UnsupportedFormatException("invalid NNP ZIP signature")
            archive = zip_parser()(source, "nnabla_zip").make_root_node(parent=node)
            node._value["zip"] = archive
            ctx.queue(archive, required=True)
            ctx._next_state(NnablaMember)
            return pparse.AGAIN

        child = source.anchor() if isinstance(source, pparse.GroupExtraction) else source
        _document(node, child, encoding)
        ctx._next_state(NnablaCompanion)
        return pparse.AGAIN


def _document(node, source, encoding):
    factory, key = {
        "text": (protobuf_text, "nnabla_text"),
        "binary": (configure_binary, "nnabla_binary"),
        "hdf5": (hdf5, "nnabla_hdf5"),
    }[encoding]
    if encoding == "hdf5" and not bytes(source.open().peek(8)) == HDF_MAGIC:
        raise pparse.UnsupportedFormatException("invalid NNabla HDF5 parameter member")
    parsed = factory()(source, key).new_result_root(parent=node)
    node._value["documents"].append({"name": source.name(), "encoding": encoding, "root": parsed})
    node.ctx().queue(parsed, required=True)


def _version(node, source):
    reader = source.open()
    size = reader.final_length()
    if size is None or size > 64:
        raise pparse.UnsupportedFormatException("invalid NNabla version member length")
    raw = bytes(reader.peek(size)).strip()
    if not VERSION_TEXT.fullmatch(raw):
        raise pparse.UnsupportedFormatException("invalid NNabla archive version")
    node._value["metadata"]["archive_version"] = raw.decode("ascii")


def _local_companions(source):
    data, start, size = source_window(source)
    if not isinstance(data, pparse.FileData) or start or size != data.length:
        return {}
    directory = Path(data.path()).absolute().parent.resolve()
    members = {}
    for name in (VERSION_NAME, *PARAMETER_NAMES):
        path = (directory / name).resolve()
        role = "version" if name == VERSION_NAME else "parameter"
        if role in members or path.parent != directory or not path.is_file():
            continue
        reader = pparse.Range.open_ended(pparse.FileData(path=str(path)).open())
        head = bytes(reader.peek(64))
        if role == "version":
            if reader.final_length() > 64 or not VERSION_TEXT.fullmatch(head.strip()):
                continue
        elif not head.startswith(b"\xc2\x0c" if name.endswith(".protobuf") else HDF_MAGIC):
            continue
        members[role] = pparse.BytesExtraction.child_of(
            source, str(path), reader, provenance=pparse.File(str(path), relative_to=source)
        )
    return members


class NnablaCompanion(NnablaParsingState):
    def parse_data(self, node):
        parser = node.ctx().parser()
        source = parser.source()
        if isinstance(source, pparse.GroupExtraction):
            members = source.members()
        elif parser.companions and node._value["format"] == "text":
            members = _local_companions(source)
        else:
            members = {}
        version = members.get("version")
        if version is not None:
            _version(node, version)
        param = members.get("parameter")
        if param is not None:
            _document(node, param, "hdf5" if param.name().lower().endswith(".h5") else "binary")
        node.ctx()._next_state(NnablaComplete)
        return pparse.ASCEND


class NnablaMember(NnablaParsingState):
    def parse_data(self, node):
        ctx = node.ctx()
        source = ctx.parser().source()
        value = node._value
        archive = value["zip"]
        entries = archive.value
        index = value["entry_index"]
        data, base, size = source_window(source)
        if index == len(entries):
            if not value["documents"] or "archive_version" not in value["metadata"]:
                raise pparse.UnsupportedFormatException("NNP needs a version member and model document")
            if size is None:
                raise ctx.not_enough(EOCD_MIN, 0, "NNP directory")
            limit = min(size, EOCD_MIN + MAX_COMMENT)
            tail = bytes(data.open(base + size - limit).peek(limit))
            if find_eocd(tail) is None:
                raise ctx.not_enough(EOCD_MIN, 0, "NNP directory")
            directory = archive.ctx().tell() - base - 4
            value["regions"].append(
                region(
                    "opaque",
                    "ZIP directory and footer",
                    directory,
                    size - directory,
                    "ZIP local-header parser ends at the first directory signature",
                )
            )
            opaque_members = sum(mark["length"] for mark in value["regions"][:-1] if mark["kind"] == "opaque")
            value["coverage"] = {"total": size, "mapped": directory - opaque_members}
            ctx._next_state(NnablaComplete)
            return pparse.ASCEND

        entry = entries[index].value
        name = entry["fname"].rsplit("/", 1)[-1]
        child = source.children()[entry["data_child"]]
        encoding = (
            "text"
            if name.lower().endswith(TEXT_SUFFIXES)
            else "binary"
            if name.lower().endswith(".protobuf")
            else "hdf5"
            if name == "parameter.h5"
            else None
        )
        if name == VERSION_NAME:
            _version(node, child)
        elif encoding:
            _document(node, child, encoding)
        if entry["comp_len"]:
            value["regions"].append(
                region(
                    "embedded" if encoding else "metadata" if name == VERSION_NAME else "opaque",
                    entry["fname"],
                    entry["data_offset"] - base,
                    entry["comp_len"],
                    "ZIP local entry payload",
                )
            )
        value["entry_index"] += 1
        return pparse.AGAIN
