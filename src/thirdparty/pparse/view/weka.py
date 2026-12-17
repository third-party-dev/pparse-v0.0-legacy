"""Weka view: classifier, training header and numeric arrays over ``lazy/java_serialization``.

A Weka ``.model`` / ``.bsi`` file is a Java serialization stream (docs/formats/FORMAT-weka.md). This
view never instantiates a class: it walks the parsed records, names every primitive array by its field
path from the root object and reads the ``weka.core.Instances`` header. The signature-checked JDK
collection profile is always on because Weka headers use ``ArrayList``/``Hashtable``/``HashMap``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.view.java_serialization import JavaSerialization

# Java primitive type code -> (registry dtype name, numpy dtype string). Java values are big-endian.
DTYPES = {
    "B": ("I8", ">i1"), "C": ("U16", ">u2"), "D": ("F64", ">f8"), "F": ("F32", ">f4"),
    "I": ("I32", ">i4"), "J": ("I64", ">i8"), "S": ("I16", ">i2"), "Z": ("BOOL", "?"),
}
# weka.core.Attribute type constants (confirmed on tiny.bsi: numeric=0, nominal=1; others from Attribute.java).
ATTRIBUTE_TYPES = {0: "numeric", 1: "nominal", 2: "string", 3: "date", 4: "relational"}
INSTANCES = "weka.core.Instances"
MAX_PATH = 64


class WekaTensor(pparse.Tensor):
    """One Java primitive array of a Weka object graph."""

    def __init__(self, weka: Weka, ident: int, name: str) -> None:
        record = weka.records[ident]
        self._weka = weka
        self._ident = ident
        self._primitive = record["primitive"]
        self.name = name
        self.nbytes: int = self._primitive["length"]

    def get_type(self) -> str:
        return DTYPES[self._primitive["kind"]][0]

    def get_shape(self) -> List[int]:
        return [self._primitive["size"]]

    def get_offsets(self) -> List[int]:
        start = self._primitive["offset"]
        return [start, start + self.nbytes]

    def get_data_bytes(self) -> bytes:
        reader = self._weka.payload(self._ident)
        return bytes(reader.peek(reader.length()))

    def as_array(self) -> Any:
        return self.as_numpy()

    def as_numpy(self) -> numpy.ndarray:
        return numpy.frombuffer(self.get_data_bytes(), dtype=numpy.dtype(DTYPES[self._primitive["kind"]][1]))


class Weka(JavaSerialization):
    """Weka model/dataset stream: roots, header, provenance and tensors."""

    DEFAULT_NAME = "data.model"

    def __init__(self, extraction: pparse.BytesExtraction | None = None, tolerant: bool = True) -> None:
        super().__init__(extraction, tolerant=tolerant, collection_profile=True)
        self._owners: Optional[Dict[int, tuple[int, str]]] = None

    # ----- object helpers -----
    def _resolve(self, ident: int) -> int:
        record = self.records[ident]
        return record["target"] if record["type"] == "reference" else ident

    def _descriptor(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Class descriptor of an object record; empty when the stream stopped before it."""
        if "descriptor" not in record:
            return {}
        descriptor = self.records[self._resolve(record["descriptor"])]
        return descriptor if descriptor["type"] == "descriptor" else {}

    def class_name(self, ident: int) -> Optional[str]:
        record = self.records[self._resolve(ident)]
        if record["type"] not in ("object", "array", "enum", "class"):
            return None
        return self._descriptor(record).get("name")

    def _value(self, ident: int) -> Any:
        ident = self._resolve(ident)
        record = self.records[ident]
        if record["type"] in ("string", "long_string"):
            return self.string(ident)
        if record["type"] == "null":
            return None
        return {"record": ident, "class": self.class_name(ident)}

    def fields(self, ident: int) -> Dict[str, Any]:
        """Return the field values of an object (superclass slots first). Objects give ``{record, class}``."""
        out: Dict[str, Any] = {}
        for slot in self.records[self._resolve(ident)].get("slots", []):
            for name, field in slot["fields"].items():
                out[name] = field["value"] if "value" in field else self._value(field["record"])
        return out

    def elements(self, ident: int) -> List[Any]:
        """Return collection/array elements (block-data framing records are skipped)."""
        record = self.records[self._resolve(ident)]
        return [self._value(child) for child in record.get("children", []) if self.records[child]["type"] != "block"]

    # ----- ownership and tensors -----
    def _ownership(self) -> Dict[int, tuple[int, str]]:
        if self._owners is None:
            owners: Dict[int, tuple[int, str]] = {}
            for ident, record in enumerate(self.records):
                for slot in record.get("slots", []):
                    for name, field in slot["fields"].items():
                        if "record" in field:
                            owners.setdefault(field["record"], (ident, name))
                index = 0
                for child in record.get("children", []):
                    if self.records[child]["type"] != "block":
                        owners.setdefault(child, (ident, f"[{index}]"))
                        index += 1
            self._owners = owners
        return self._owners

    def path(self, ident: int) -> str:
        """Field path of a record from its root, e.g. ``J48/m_root/m_localModel/m_distribution``."""
        owners = self._ownership()
        parts: List[str] = []
        while ident in owners and len(parts) < MAX_PATH:
            ident, label = owners[ident]
            parts.append(label)
        root = f"{self.root_index(ident)}:{(self.class_name(ident) or '?').rsplit('.', 1)[-1]}"
        return "/".join([root, *reversed(parts)])

    def root_index(self, ident: int) -> int:
        roots = self.root_node()._value["roots"]
        return roots.index(ident) if ident in roots else -1

    def tensors(self) -> List[WekaTensor]:
        return [
            WekaTensor(self, ident, self.path(ident))
            for ident, record in enumerate(self.records)
            if record["type"] == "array" and "primitive" in record
        ]

    def tensor(self, name: str) -> WekaTensor:
        for tensor in self.tensors():
            if tensor.name == name:
                return tensor
        raise KeyError(name)

    # ----- model, header, provenance -----
    def roots_info(self) -> List[Dict[str, Any]]:
        info = []
        for ident in self.root_node()._value["roots"]:
            record = self.records[ident]
            entry: Dict[str, Any] = {"offset": record["offset"], "length": record.get("length"), "type": record["type"]}
            descriptor = self._descriptor(record) if record["type"] == "object" else {}
            if descriptor:
                entry.update(class_name=descriptor["name"], suid=descriptor["suid"])
            info.append(entry)
        return info

    def classifier(self) -> Optional[Dict[str, Any]]:
        """First root that is a ``weka.*`` object other than Instances (the trained scheme), with scalar config."""
        for ident in self.root_node()._value["roots"]:
            name = self.class_name(ident)
            if name and name.startswith("weka.") and name != INSTANCES:
                config = {k: v for k, v in self.fields(ident).items() if not isinstance(v, dict)}
                return {"class_name": name, "record": ident, "config": config}
        return None

    def header(self) -> Optional[Dict[str, Any]]:
        """The ``weka.core.Instances`` root (training header, or the dataset of a ``.bsi``), or None."""
        for ident in self.root_node()._value["roots"]:
            if self.class_name(ident) != INSTANCES:
                continue
            fields = self.fields(ident)
            attributes = []
            for item in self.elements(fields["m_Attributes"]["record"]) if isinstance(fields.get("m_Attributes"), dict) else []:
                attr = self.fields(item["record"])
                kind = attr.get("m_Type")
                entry: Dict[str, Any] = {
                    "name": attr.get("m_Name"), "index": attr.get("m_Index"), "type": ATTRIBUTE_TYPES.get(kind, kind),
                }
                info = attr.get("m_AttributeInfo")
                if isinstance(info, dict) and self.class_name(info["record"]) == "weka.core.NominalAttributeInfo":
                    values = self.fields(info["record"]).get("m_Values")
                    entry["values"] = self.elements(values["record"]) if isinstance(values, dict) else []
                attributes.append(entry)
            return {
                "relation": fields.get("m_RelationName"), "class_index": fields.get("m_ClassIndex"),
                "attributes": attributes, "record": ident,
                "rows": len(self.elements(fields["m_Instances"]["record"])) if isinstance(fields.get("m_Instances"), dict) else None,
            }
        return None

    def metadata(self) -> Dict[str, Any]:
        classifier = self.classifier()
        header = self.header()
        return {
            "stream_version": self.root_node()._value.get("version"),
            "roots": self.roots_info(),
            "classifier": classifier["class_name"] if classifier else None,
            "relation": header["relation"] if header else None,
        }

    def regions(self) -> List[Dict[str, Any]]:
        return self.coverage()["regions"]
