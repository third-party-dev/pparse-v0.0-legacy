"""Inspect LiteRT-LM sections and the tensors and graphs inside TFLite models."""

from __future__ import annotations

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.litertlm import MODULE
from thirdparty.pparse.lazy.litertlm.state import PROTO_TYPES, protobuf_options
from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.view.base import View
from thirdparty.pparse.view.tflite import Tensor, TFLite


class LiteRtLm(View):
    PARSER_MODULE = MODULE
    RESULT_KEY = "litertlm"
    DEFAULT_NAME = "unnamed.litertlm"

    def metadata(self) -> list[dict]:
        return self.root_node().value.get("metadata", [])

    def sections(self) -> list[dict]:
        return self.root_node().value.get("sections", [])

    def regions(self) -> list[dict]:
        return self.root_node().value.get("regions", [])

    def section(self, index: int) -> pparse.Extraction:
        return self._extraction.children()[self.sections()[index]["child"]]

    def protobuf(self, index: int) -> pparse.Node:
        child = self.section(index)
        message = PROTO_TYPES[self.sections()[index]["type"]]
        root = child.results().get("protobuf")
        if root is None:
            factory = pparse.default_registry().parser("thirdparty.pparse.lazy.protobuf")
            root = factory(**protobuf_options(message))(child).new_result_root()
        return root.load()

    def model(self, index: int) -> TFLite:
        if self.sections()[index]["type"] != "TFLiteModel":
            raise ValueError(f"Section {index} is not a TFLite model")
        child = self.section(index)
        view = TFLite(extraction=child, tolerant=self.tolerant)
        root = child.results().get(TFLite.RESULT_KEY)
        if root is None:
            factory = pparse.default_registry().parser(TFLite.PARSER_MODULE)
            parser = factory(**view.parser_options(child.name()))(child, TFLite.RESULT_KEY)
            root = parser.new_result_root()
        root.load()
        view._after_load()
        return view

    def graph(self, index: int) -> dict:
        return self.model(index).graph()

    @staticmethod
    def _model_type(section: dict) -> str | None:
        types = {item["value"] for item in section["items"] if item["key"] == "model_type"}
        return types.pop() if len(types) == 1 else None

    def weight_ref(self, model_index: int, tensor: Tensor) -> dict:
        """Resolve a TFLite tensor reference within this bundle."""
        ref = tensor.data_ref()
        if ref["kind"] != "external-group":
            if ref["offset"] is not None:
                ref["offset"] += self.sections()[model_index]["offset"]
            return ref

        group = ref["group"]
        owner = None
        if group == "tflite_weights":
            owner = self._model_type(self.sections()[model_index])
        elif isinstance(group, str) and group.startswith("tflite_weights:"):
            owner = group.split(":", 1)[1] or None

        matches = [
            section
            for section in self.sections()
            if section["type"] == "TFLiteWeights" and owner is not None and self._model_type(section) == owner
        ]
        offset, length = ref["offset"], ref["length"]
        if len(matches) != 1 or offset is None or length is None or offset + length > matches[0]["length"]:
            return {
                **ref,
                "kind": "missing",
                "name": "external tensor data",
                "evidence": "no unique in-bounds weight range for this group",
            }
        section = matches[0]
        return {
            **ref,
            "kind": "external-group",
            "offset": section["offset"] + offset,
            "section": section["index"],
            "section_offset": offset,
        }

    def tensor_data(self, model_index: int, tensor: Tensor) -> bytes:
        ref = self.weight_ref(model_index, tensor)
        if ref["kind"] == "missing":
            raise pparse.UnsupportedFormatException(f"Missing LiteRT-LM weights for {tensor.name!r}")
        if ref["kind"] != "external-group":
            return bytes(tensor.get_data_bytes())
        window = SourceWindow(self.section(ref["section"]))
        data = window.read(window.start + ref["section_offset"], ref["length"])
        if len(data) != ref["length"]:
            raise pparse.EndOfDataException(f"Truncated LiteRT-LM weights for {tensor.name!r}")
        return data
