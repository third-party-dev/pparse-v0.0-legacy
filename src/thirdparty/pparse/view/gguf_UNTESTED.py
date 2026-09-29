#!/usr/bin/env python3

# view/gguf.py
# Note: gguf lazy parser _initially_ written by LLM. 

from __future__ import annotations

from typing import Any, Optional

import logging

import numpy

log = logging.getLogger(__name__)

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lazy.gguf import configure_pparser as configure_gguf_pparser
from thirdparty.pparse.lazy.gguf.meta import GgmlType

class Tensor(pparse.Tensor):
    "GGUF tensor wrapper"

    def __init__(self, gguf: 'GGUF', name: str, info: dict, data_node: Optional[pparse.Node]) -> None:
        self._gguf = gguf,
        self._name = name
        self._info = info
        self._data_node = data_node

    def ggml_type(self) -> int:
        return self._info['ggml_type']
    
    def ggml_type_name(self) -> str:
        return self._info['ggml_type_name']
    
    def is_quantized(self) -> bool:
        return self._info['ggml_type'] not in GgmlType.STTYPES

    def get_type(self) -> str:
        gtype = self._info['ggml_type']
        return GgmlType.STTYPES.get(gtype, self._info['ggml_type_name'])
    
    def get_shape(self) -> list[int]:
        return list(reversed(self._info['dims']))
    
    def get_data_bytes(self) -> bytes:
        if self._data_node is None:
            raise Exception(f"gguf: no data node for tensor '{self._name}' (unknown ggml_type)")
        return self._data_node.value
    
    def as_array(self) -> Any:
        raise NotImplementedError()
    
    def as_numpy(self) -> numpy.ndarray:
        gtype = self._info['ggml_type']
        if gtype not in GgmlType.STTYPES:
            raise NotImplementedError(f"gguf: as_numpy not supported forquntized type {self._info['ggml_type_name']}")
        data = self.get_data_bytes()
        sttype = GgmlType.STTYPES[gtype]
        if sttype == "BF16":
            u16 = numpy.frombuffer(data, dtype=numpy.uint16)
            u32 = u16.astype(numpy.uint32) <<16
            arr = u32.view(numpy.float32)
        else:
            arr = numpy.frombuffer(data, dtype=pparse.Tensor.STTYPE_NP_MAP[sttype])
        return arr.reshape(self.get_shape())

class GGUF:

    def __init__(self, extraction: Optional[pparse.BytesExtraction] = None) -> None:
        self._extraction = extraction
    
    def _parse(self, data_source: Any, fname: str = "unnamed.gguf", recursion: Optional[pparse.RecursionControl] = None) -> 'GGUF':
        try:
            data_range = pparse.Range(data_source.open(), data_source.length)
            self._extraction = pparse.BytesExtraction(name=fname, reader=data_range)
            parser = configure_gguf_pparser()(self._extraction, 'gguf')

            self._extraction.add_result('gguf', parser.make_root_node())
            self._extraction._result['gguf'].load(recursion=recursion)

        except pparse.EndOfDataException as e:
            log.warning(f"gguf: truncated data: {e}")
        except Exception as e:
            print(e)
            import traceback
            traceback.print_exc()
        
        return self
    
    def root_node(self) -> pparse.Node:
        return self._extraction._result['gguf']
    
    def open_fpath(self, fpath: str, recursion: Optional[pparse.RecursionControl] = None) -> 'GGUF':
        return self._parse(pparse.FileData(path=fpath), fname=fpath, recursion=recursion)
    
    def from_bytesio(self, bytes_io: Any, fname: str = "unnamed.gguf", recursion: Optional[pparse.RecursionControl] = None) -> 'GGUF':
        return self._pparse(pparse.BytesIoData(bytes_io=bytes_io), fname=fname, recursion=recursion)

    # --- accessors ---

    def version(self) -> int:
        return self.root_node().value['version']

    def metadata(self) -> dict:
        return self.root_node().value['metadata']
    
    def tensor_names(self) -> list[str]:
        return list(self.root_node().value['tensor_info'].keys())
    
    def tensor(self, name:str) -> Tensor:
        root = self.root_node().value
        if name not in root['tensor_info']:
            raiseValueError(f"No tensor found with name: {name}")
        info = root['tensor_info'][name]
        data_node = root['tensors'].get(name)
        return Tensor(self, name, info, data_node)

