"""Progressive metadata parsing over the existing bounded lazy JSON parser."""

from __future__ import annotations

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.zarr import metadata
from thirdparty.pparse.lib.derive import source_window


class ZarrState(pparse.State):
    """Base class for Zarr metadata states."""


class ZarrComplete(ZarrState, pparse.CompleteState):
    """Terminal state."""


class ZarrStart(ZarrState):
    def parse_data(self, node: pparse.Node) -> int:
        ctx = node.ctx()
        source = ctx.parser().source()
        _, _, size = source_window(source)
        if size is None:
            raise pparse.EndOfDataException("Zarr metadata extent is pending")
        if size > ctx.parser().max_metadata_bytes:
            raise pparse.UnsupportedFormatException("Zarr metadata exceeds byte limit")
        parser = pparse.default_registry().parser("thirdparty.pparse.lazy.json")()(source, "zarr_json")
        root = parser.new_result_root(parent=node)
        node._value["json"] = root
        node._value["length"] = size
        ctx.queue(root, required=True)
        ctx._next_state(ZarrValidate)
        return pparse.AGAIN


class ZarrValidate(ZarrState):
    def parse_data(self, node: pparse.Node) -> int:
        root = node._value["json"]
        document = metadata.plain(root.value)
        name = node.ctx().parser().metadata_name
        if name in metadata.AUXILIARY:
            if not isinstance(document, dict):
                raise pparse.UnsupportedFormatException("Zarr auxiliary metadata must be a JSON object")
            node._value.update(document=document, node_type="auxiliary")
        else:
            match = metadata.classify(name, document)
            if match is None:
                raise pparse.UnsupportedFormatException(f"invalid Zarr layout in {name}")
            version, kind = match
            node._value.update(version=version, node_type=kind, document=document)
            if version == 3:
                node._value["required_extensions"] = metadata.required_unknown(document)
        node.ctx()._next_state(ZarrComplete)
        return pparse.ASCEND
