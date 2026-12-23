"""TensorRT plan envelope, provenance and bounded byte ranges."""

import thirdparty.pparse.lib as pparse
from thirdparty.pparse.lib.derive import source_window
from thirdparty.pparse.view.base import View


class TensorRT(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.tensorrt"
    RESULT_KEY = "tensorrt"
    DEFAULT_NAME = "unnamed.plan"

    @property
    def metadata(self):
        return self.root_node().value.get("metadata", {})

    def regions(self):
        return iter(self.root_node().value.get("regions", ()))

    def region_reader(self, region):
        data, base, size = source_window(self._extraction)
        start, length = region["offset"], region["length"]
        if size is None or not (0 <= start <= size and 0 <= length <= size - start):
            raise ValueError("TensorRT region is outside the extraction")
        return pparse.Range(data.open(base + start), length)


class TensorRTPayload(TensorRT):
    """Opt-in inspection of modern NGNE tensor metadata and CUDA bundles."""

    PARSER_OPTIONS = {"inspect_payload": True, "inspect_nael": True}
