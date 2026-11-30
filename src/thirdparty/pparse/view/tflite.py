#!/usr/bin/env python3

from __future__ import annotations

from typing import Any, Optional

import logging

log = logging.getLogger(__name__)

import struct
import numpy

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.view.base import View


class Tensor(pparse.Tensor):
    # TFlite3 Tensor Types
    FLOAT32: int = 0  #
    FLOAT16: int = 1  # not supported
    INT32: int = 2  #
    UINT8: int = 3  #
    INT64: int = 4  #
    STRING: int = 5  # not supported
    BOOL: int = 6  # not supported
    INT16: int = 7  #
    COMPLEX64: int = 8  # not supported
    INT8: int = 9  #
    FLOAT64: int = 10  #
    COMPLEX128: int = 11  # not supported
    UINT64: int = 12  #
    UINT32: int = 15  #
    UINT16: int = 16  #

    TF_TO_ST_TYPE: dict[int, str] = {
        INT8: "I8",
        UINT8: "U8",
        INT16: "I16",
        UINT16: "U16",
        INT32: "I32",
        UINT32: "U32",
        INT64: "I64",
        UINT64: "U64",
        FLOAT32: "F32",
        FLOAT64: "F64",
    }


    def __init__(self, entry: Any, buffer: Any) -> None:
        self._entry = entry
        self._buffer = buffer


    def get_type(self) -> str:
        # Type defaults to FLOAT32 when not defined.
        _type = 0
        if 'type' in self._entry:
            _type = struct.unpack('B', self._entry['type'])[0]
        return Tensor.TF_TO_ST_TYPE[_type]


    def get_shape(self) -> list[Any]:
        return list(self._entry['shape'].value)


    def get_data_bytes(self) -> Any:
        if 'data' not in self._buffer:
            return b''
        return self._buffer['data'].value


    def as_array(self) -> None:
        raise NotImplementedError()


    def as_numpy(self) -> Any:
        # In tflite, if DataLength() is 0, DataAsNumpy returns 0.
        data = self.get_data_bytes()
        if len(data) == 0:
            return 0
        res = numpy.frombuffer(data, dtype=Tensor.STTYPE_NP_MAP[self.get_type()])
        res.reshape(self.get_shape())
        return res


class TFLite(View):
    """TFLite models (flatbuffers with the tflite schema)."""

    PARSER_MODULE = "thirdparty.pparse.lazy.flatbuffers"
    RESULT_KEY = "flatbuffers"
    DEFAULT_NAME = "unnamed.tflite"


    def __init__(self, extraction: Optional[pparse.BytesExtraction] = None, tolerant: bool = True) -> None:
        super().__init__(extraction, tolerant=tolerant)
        self._tensors: dict[str, Tensor] = {}


    def parser_options(self, fname: str) -> dict:
        from pathlib import Path

        return {
            "ext_list": [Path(fname).suffix],
            "pkg_namespace": "thirdparty.pparse.data",
            "relative_path": "fbs/tflite/schema.json",
        }


    def _after_load(self) -> None:
        root_table = self.root_node().value['root_table'].value
        buffers = root_table['buffers'].value
        for _entry in root_table['subgraphs'].value[0].value['tensors'].value:
            entry = _entry.value
            buffer = buffers[entry['buffer']].value
            self._tensors[entry['name']] = Tensor(entry, buffer)


    def tensor_names(self) -> list[str]:
        return list(self._tensors.keys())


    def tensor(self, name: str) -> Tensor:
        return self._tensors[name]
