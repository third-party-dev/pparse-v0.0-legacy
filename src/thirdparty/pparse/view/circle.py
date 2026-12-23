"""Samsung ONE Circle models (``.circle``, ``CIR0``): the TFLite view with Circle's schema and rules.

Layout and evidence: ``docs/formats/FORMAT-circle.md``. What differs from TFLite: signed tensor types and operator
codes, four-bit and block types, weight compression, and data offsets that are relative to the Circle file.
"""

from __future__ import annotations

import io
from typing import Any, Dict, List, Optional

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.flatbuffers import CIRCLE_OPTIONS
from thirdparty.pparse.view import fbs, tflite
from thirdparty.pparse.view.base import View

# Block types: name -> (elements per block, bytes per block), GGML layouts bundled with ONE.
GGML_BLOCKS = {"GGML_Q4_0": (32, 18), "GGML_Q4_1": (32, 20), "GGML_Q8_0": (32, 34), "GGML_Q8_1": (32, 36)}
TENSOR_TYPES = {
    **tflite.TENSOR_TYPES,
    **{name: (name, None) for name in GGML_BLOCKS},
    "MXFP4": ("MXFP4", None),
    "MXINT8": ("MXINT8", None),
}
RUN_MODEL = "RUN_MODEL"


class _Schema(tflite._Schema):
    PATH = CIRCLE_OPTIONS["relative_path"]
    NAMESPACE = "circle"
    _cache = None


class Tensor(tflite.Tensor):
    SCHEMA = _Schema
    TYPES = TENSOR_TYPES

    @property
    def compression(self) -> str:
        value = int(fbs.get(self._entry, "compression_type", 0))
        return _Schema.get().enum("CompressionType").get(value, f"COMPRESSION_{value}")

    @property
    def nbytes(self) -> Optional[int]:
        """Dense, uncompressed length; ``None`` when the storage rule is not known."""
        if self.compression != "NONE":
            return None
        block = GGML_BLOCKS.get(self.type_name)
        if block is None:
            return super().nbytes
        blocks, rest = divmod(self.elem_count, block[0])
        return None if rest or self.sparsity else blocks * block[1]

    def as_numpy(self) -> Any:
        if self.compression != "NONE" or self.sparsity:
            raise NotImplementedError(f"{self.name}: compressed or sparse data is kept as raw bytes")
        return super().as_numpy()

    def as_dict(self) -> Dict[str, Any]:
        return {**super().as_dict(), "compression": self.compression, "has_rank": bool(fbs.get(self._entry, "has_rank", False))}


class OperatorCode(tflite.OperatorCode):
    SCHEMA = _Schema

    def __init__(self, table: dict) -> None:
        super().__init__(table)
        self.raw = (int(fbs.get(table, "deprecated_builtin_code", 0)), int(fbs.get(table, "builtin_code", 0)))

    @staticmethod
    def _select(extended: int, deprecated: int) -> int:
        # ONE's rule: the signed legacy byte, unless it is the placeholder 127.
        return extended if deprecated == tflite.PLACEHOLDER_FOR_GREATER_OP_CODES else deprecated


class Operator(tflite.Operator):
    SCHEMA = _Schema

    def as_dict(self) -> Dict[str, Any]:
        found = super().as_dict()
        found["raw_builtin_codes"] = self.code.raw if self.code else None
        offset, size = self.large_custom_options
        if offset >= tflite.EXTERNAL_OFFSET_MIN:
            found["custom_options_ref"] = {"offset": offset, "length": size}
        return found


class SubGraph(tflite.SubGraph):
    TENSOR = Tensor
    OPERATOR = Operator


class CircleTraining(View):
    """The ``CTR0`` buffer named ``CIRCLE_TRAINING`` in a Circle model's metadata."""

    PARSER_MODULE = "thirdparty.pparse.lazy.flatbuffers"
    RESULT_KEY = "flatbuffers"
    DEFAULT_NAME = "unnamed.circletr"
    PARSER_OPTIONS = {**CIRCLE_OPTIONS, "ext_list": [".circletr"], "relative_path": "fbs/circle/traininfo.json"}

    def as_dict(self) -> Dict[str, Any]:
        table = fbs.root_table(self)
        parser = self.root_node().ctx().parser()
        enums = {enum["name"].split(".")[-1]: {int(v.get("value", 0)): v["name"] for v in enum["values"]} for enum in parser.schema.enums}

        def options(key: str) -> Dict[str, Any]:
            node = table.get(key + "_type")
            return {"type": fbs.union_type(node), **fbs.unwrap(node)} if isinstance(node, pparse.Node) else {}

        return {
            "version": fbs.get(table, "version", 0),
            "optimizer": enums["Optimizer"].get(fbs.get(table, "optimizer", 0)),
            "optimizer_options": options("optimizer_opt"),
            "loss": enums["LossFn"].get(fbs.get(table, "lossfn", 0)),
            "loss_options": options("lossfn_opt"),
            "loss_reduction": enums["LossReductionType"].get(fbs.get(table, "loss_reduction_type", 0)),
            "epochs": fbs.get(table, "epochs", 0),
            "batch_size": fbs.get(table, "batch_size", 0),
            "trainable_ops": list(fbs.get(table, "trainable_ops", ())),
        }


class Circle(tflite.TFLite):
    """Circle models (flatbuffers with the circle schema)."""

    DEFAULT_NAME = "unnamed.circle"
    FORMAT = "circle"
    SUBGRAPH = SubGraph
    OPERATOR_CODE = OperatorCode

    def parser_options(self, fname: str) -> dict:
        return dict(CIRCLE_OPTIONS)

    # ----- raw ranges -----
    def custom_options(self, operator: Operator) -> bytes:
        """Custom options of an operator, inline or at their file offset."""
        offset, size = operator.large_custom_options
        if offset >= tflite.EXTERNAL_OFFSET_MIN:
            return self._read_at(offset, size)
        return bytes(operator.custom_options or b"")

    def dependencies(self) -> List[Dict[str, Any]]:
        """Models that RUN_MODEL operators refer to. The paths are reported, never opened."""
        return [
            {"subgraph": sg.index, "operator": op.index, "location": op.options.get("location"), "signature": op.options.get("signature") or None}
            for sg in self.subgraphs()
            for op in sg.operators
            if op.code is not None and op.code.builtin_name == RUN_MODEL
        ]

    def graph(self) -> Dict[str, Any]:
        return {**super().graph(), "dependencies": self.dependencies()}

    # ----- provenance -----
    def metadata(self) -> Dict[str, Any]:
        """Description, signatures and metadata buffers by reference; ``training`` is the decoded ``CTR0`` buffer.

        Buffers are not read, except the first bytes of each metadata buffer and the training one.
        """
        buffers = self._buffers()
        entries = []
        found: Dict[str, Any] = {
            "version": self.version,
            "description": self.description,
            "entries": entries,
            "legacy_metadata_buffers": list(fbs.get(self._model(), "metadata_buffer", ())),
            "signatures": self.signatures(),
            "operator_codes": [
                {"name": c.name, "builtin_code": c.builtin_code, "version": c.version, "raw": c.raw} for c in self.operator_codes()
            ],
        }
        for item in fbs.items(self._model(), "metadata"):
            index = int(fbs.get(item, "buffer", 0))
            entry: Dict[str, Any] = {"name": fbs.get(item, "name"), "buffer": index, "offset": None, "length": 0}
            entries.append(entry)
            if index >= len(buffers):
                entry["error"] = "buffer index out of range"
                continue
            entry["offset"], entry["length"] = self._buffer_range(buffers[index])
            if entry["length"] >= 8 and self._read_at(entry["offset"], 8)[4:] == b"CTR0":
                entry["identifier"] = "CTR0"
                training = CircleTraining().from_bytesio(io.BytesIO(self._read_at(entry["offset"], entry["length"])))
                if training.complete:
                    found["training"] = training.as_dict()
                else:
                    entry["error"] = str(training.errors[0])
        return found

    def _buffer_range(self, node: pparse.Node) -> Any:
        """Extraction-relative ``(offset, length)`` of a buffer's bytes, ``(None, 0)`` when it has none."""
        table = node.value
        offset = int(fbs.get(table, "offset", 0))
        if offset >= tflite.EXTERNAL_OFFSET_MIN:
            return offset, int(fbs.get(table, "size", 0))
        if "data" in table:
            return self._buffer_data_location(node.tell())
        return None, 0

    # ----- checks and file map -----
    def check_tensors(self) -> List[str]:
        """Tensors whose stored length is not what dtype and shape say, or whose data lies outside the file."""
        window = self._source()
        end = window.end()
        size = None if end is None else end - window.start
        problems = []
        for sg in self.subgraphs():
            for tensor in sg.tensors:
                ref = tensor.data_ref()
                label = f"subgraph {sg.index} tensor {tensor.index}"
                if ref["kind"] == "none" or not ref["length"]:
                    continue
                if size is not None and ref["offset"] + ref["length"] > size:
                    problems.append(f"{label}: data {ref['offset']}+{ref['length']} lies outside the file")
                if tensor.nbytes is not None and tensor.nbytes != ref["length"]:
                    problems.append(f"{label}: {ref['length']} bytes stored, {tensor.nbytes} expected")
        return problems

    def file_map(self) -> List[Dict[str, Any]]:
        """Every byte named: FlatBuffers objects by their own extents, payloads, external ranges, padding, opaque."""
        window = self._source()
        end = window.end()
        if end is None:
            raise pparse.EndOfDataException("file size is not known yet")
        size = end - window.start
        used = {t.buffer_index for sg in self.subgraphs() for t in sg.tensors}
        names = {int(fbs.get(m, "buffer", 0)): fbs.get(m, "name") for m in fbs.items(self._model(), "metadata")}
        extra = []
        for index, node in enumerate(self._buffers()):
            offset, length = self._buffer_range(node)
            if not length or offset + length > size:
                continue
            region = dict(kind="data", name=f"buffer[{index}]", offset=offset, length=length, evidence="E5")
            if index not in used:
                region.update(kind="opaque", evidence="E0")
                if index in names:
                    region["name"] = f"buffer[{index}] metadata {names[index]}"
                    if length >= 8 and self._read_at(offset, 8)[4:] == b"CTR0":
                        region.update(kind="embedded", format="flatbuffers:CTR0", evidence="E5")
            extra.append(region)
        for sg in self.subgraphs():
            for op in sg.operators:
                offset, length = op.large_custom_options
                if offset >= tflite.EXTERNAL_OFFSET_MIN and length and offset + length <= size:
                    extra.append(dict(kind="opaque", name=f"subgraph[{sg.index}].operators[{op.index}].custom_options",
                                      offset=offset, length=length, evidence="E5"))
        archive = self.appended_zip()
        if archive:
            extra.append(dict(kind="embedded", format="zip", name="appended zip", offset=archive["offset"], length=archive["length"], evidence="E3"))
        found, _problems = fbs.extents(window, self.root_node().ctx().parser().schema)
        return fbs.file_map(window, found, extra)

    def coverage(self) -> Dict[str, Any]:
        return fbs.coverage(self.file_map())
