"""IMGDNN: identification only; the whole file is one opaque region (docs/formats/FORMAT-imgdnn.md)."""

from __future__ import annotations

from typing import Any, Dict, List

from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.view.base import View
from thirdparty.pparse.view.fbs import coverage


class Imgdnn(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.imgdnn"
    RESULT_KEY = "imgdnn"
    DEFAULT_NAME = "unnamed.dnn"

    def metadata(self) -> Dict[str, Any]:
        return {"format": "imgdnn", "size": self._size(), "layout": "undocumented"}

    def _size(self) -> int:
        window = SourceWindow(self._extraction)
        return window.remaining(window.start) or 0

    def regions(self) -> List[Dict[str, Any]]:
        start = self.root_node().value.get("data_offset", 0)
        return [dict(kind="opaque", name="imgdnn_data", offset=start, length=self._size() - start,
                     evidence="undocumented layout; only the 6-byte magic is known")]

    def coverage(self) -> Dict[str, Any]:
        return coverage(self.regions())
