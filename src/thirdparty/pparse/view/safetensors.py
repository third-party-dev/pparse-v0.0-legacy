#!/usr/bin/env python3

from __future__ import annotations

from typing import Any, Optional

import logging
import struct

import numpy

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.view.base import View


class Tensor:
    STTYPE_STRUCT: dict[str, str] = {
        "I8": "b",
        "U8": "B",
        "I16": "h",
        "U16": "H",
        "I32": "i",
        "U32": "I",
        "I64": "q",
        "U64": "Q",
        "F32": "f",
        "F64": "d",
    }

    STTYPE_SIZE: dict[str, int] = {
        "I8": 1,
        "U8": 1,
        "I16": 2,
        "U16": 2,
        "I32": 4,
        "U32": 4,
        "I64": 8,
        "U64": 8,
        "F32": 4,
        "F64": 8,
    }


    def __init__(self, safetensors: SafeTensors, node_map: pparse.Node) -> None:
        self._safetensors = safetensors
        self._reader = self._safetensors._extraction.open()
        self._node_map = node_map


    def get_type(self) -> str:
        return self._node_map.value["dtype"].upper()


    def get_shape(self) -> Any:
        return self._node_map.value["shape"].value


    def get_offsets(self) -> Any:
        return self._node_map.value["data_offsets"].value


    def get_data_bytes(self) -> None:
        # TODO: Sanity check input.
        header_length = self._safetensors.header_length()
        offsets = self.get_offsets()
        length = offsets[1] - offsets[0]
        self._reader.seek(offsets[0] + header_length + 8)
        # TODO: Do we have type aligned length of data?
        self._data = self._reader.read(length)

        if len(self._data) < length:
            raise Exception(f"Missing tensor data: {len(self._data)}/{length} @ {offsets[0]}")


    def as_array(self) -> Any:
        # TODO: Sanity check input.
        self.get_data_bytes()
        dtype = self.get_type()
        struct_type = Tensor.STTYPE_STRUCT[dtype]
        sttype_size = Tensor.STTYPE_SIZE[dtype]
        count = int(len(self._data) / sttype_size)
        return struct.unpack(f"<{struct_type * count}", self._data)


    def as_numpy(self) -> Any:
        self.get_data_bytes()
        dtype = self.get_type()
        struct_type = Tensor.STTYPE_STRUCT[dtype]
        shape = self.get_shape()
        return numpy.frombuffer(self._data, dtype=numpy.dtype(f"<{struct_type}")).reshape(shape)


class SafeTensors(View):
    """A safetensors file."""

    PARSER_MODULE = "thirdparty.pparse.lazy.safetensors"
    RESULT_KEY = "safetensors"
    DEFAULT_NAME = "unnamed.safetensors"


    def header_length(self) -> int:
        if not self._extraction:
            raise Exception("No parsed extraction found.")

        return self._extraction._result['safetensors'].value['header_length']


    def header(self) -> Any:
        if not self._extraction:
            raise Exception("No parsed extraction found.")

        st_init = self._extraction._result['safetensors']
        hdr_init = st_init.value['header']
        hdr_map = hdr_init.value.value

        return hdr_map


    # ! UNTESTED
    def metadata(self) -> Any:
        if not self._extraction:
            raise Exception("No parsed extraction found.")

        hdr_map = self.header()
        return hdr_map["__metadata__"]


    def tensor(self, name: str) -> Tensor:
        if not self._extraction:
            raise Exception("No parsed extraction found.")

        hdr_map = self.header()
        if name not in hdr_map:
            raise ValueError(f"No tensor found with name: {name}")
        return Tensor(self, hdr_map[name])


    def tensor_names(self) -> list[str]:

        tensor_dict = self._extraction._result['safetensors'].value['tensors']
        return [k for k in tensor_dict if k != "__metadata__"]
        # return self.header().keys()


    # ! UNTESTED
    def as_arc_hash(self, hashed_data_path: Optional[str] = None) -> str:
        import hashlib
        import json
        from collections import OrderedDict

        result = OrderedDict()
        tensor_names = sorted(self.tensor_names())

        for tensor_name in tensor_names:
            tensor = self.tensor(tensor_name)

            result[tensor_name] = OrderedDict()
            result[tensor_name]["dtype"] = tensor.get_type()
            result[tensor_name]["shape"] = tensor.get_shape()

        sane_json = json.dumps(result, indent=None, separators=(",", ":"))
        if hashed_data_path is not None:
            with open(hashed_data_path, "wb") as fobj:
                fobj.write(sane_json.encode("utf-8"))
        return hashlib.sha256(sane_json.encode("utf-8")).hexdigest()


class SafeTensorsIndexTensor(pparse.Tensor):
    STTYPE_STRUCT: dict[str, str] = {
        "I8": "b",
        "U8": "B",
        "I16": "h",
        "U16": "H",
        "I32": "i",
        "U32": "I",
        "I64": "q",
        "U64": "Q",
        "F32": "f",
        "F64": "d",
    }

    STTYPE_SIZE: dict[str, int] = {
        "I8": 1,
        "U8": 1,
        "I16": 2,
        "U16": 2,
        "I32": 4,
        "U32": 4,
        "I64": 8,
        "U64": 8,
        "F32": 4,
        "F64": 8,
    }


    def __init__(self, name: str, tensor_node: dict[str, Any]) -> None:
        self._name = name
        self._tensor_node = tensor_node


    # Return (safetensors equivalent) type
    def get_type(self) -> str:
        return self._tensor_node['header'].value['dtype']


    # Return (safetensors equivalent) shape
    def get_shape(self) -> Any:
        return self._tensor_node['header']._value['shape'].value


    # Return raw data as extracted from source
    def get_data_bytes(self) -> Any:
        return self._tensor_node['data'].value


    # Return raw data as python array of dtype
    def as_array(self) -> None:
        raise NotImplementedError()


    def as_numpy(self) -> Any:
        dtype = numpy.dtype(f"<{SafeTensorsIndexTensor.STTYPE_STRUCT[self.get_type()]}")
        shape = self.get_shape()
        data = self.get_data_bytes()
        return numpy.frombuffer(data, dtype=dtype).reshape(shape)


# ! UNTESTED
class SafeTensorsIndex(View):
    """A sharded safetensors model (index JSON plus shard files)."""

    PARSER_MODULE = "thirdparty.pparse.lazy.safetensors.index"
    RESULT_KEY = "safetensors_index"
    DEFAULT_NAME = "unnamed.index.json"


    # def safetensors_names(self):
    #     return self._safetensors_files.keys()
    # def safetensors(self, name):
    #     return self._safetensors_files[name]
    # def metadata(self):
    #     if not self._extraction:
    #         raise Exception("No parsed extraction found.")
    #     return self._extraction._result["safetensors_index"].value.value["metadata"]
    def tensor(self, name: str) -> SafeTensorsIndexTensor:
        tensor_node = self._extraction._result['safetensors_index'].value['tensors'][name]
        return SafeTensorsIndexTensor(name, tensor_node)


    def tensor_names(self) -> list[str]:
        return list(self._extraction._result['safetensors_index'].value['tensors'].keys())
