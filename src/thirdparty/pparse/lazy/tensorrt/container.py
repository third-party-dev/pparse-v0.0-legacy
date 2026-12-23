"""Expose independently identified foreign plan sections to the scanner."""

from thirdparty.pparse.lazy.cuda_fatbin.container import CudaChildren


class TensorRTContainer(CudaChildren):
    sample_container = "tensorrt"

    def __init__(self):
        super().__init__((".fatbin",))

    def entries(self, extraction):
        for child in extraction.children():
            name = child.name()
            if name.startswith(("NAEL-", "NGNE-")):
                yield self.entry(child)
            if name.startswith("NAEL-"):
                yield from super().entries(child)
