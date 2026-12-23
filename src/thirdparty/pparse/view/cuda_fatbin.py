"""Inspect CUDA GPU code images without loading the stored payloads."""

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import source_window
from thirdparty.pparse.view.base import View


class CudaFatbin(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.cuda_fatbin"
    RESULT_KEY = "cuda-fatbin"
    DEFAULT_NAME = "unnamed.fatbin"

    def entries(self):
        return iter(self.root_node().value.get("entries", ()))

    def regions(self):
        return iter(self.root_node().value.get("regions", ()))

    def coverage(self):
        return self.root_node().value.get("coverage", {})

    def region_reader(self, region):
        data, base, size = source_window(self._extraction)
        offset, length = region["offset"], region["length"]
        if size is None or not (0 <= offset <= size and 0 <= length <= size - offset):
            raise ValueError("CUDA fatbinary region is outside the extraction")
        return pparse.Range(data.open(base + offset), length)
