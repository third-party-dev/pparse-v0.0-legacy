"""Cambricon offline models: inputs and outputs, stored segments, file map. The compiled code stays opaque."""

from __future__ import annotations

from typing import Any, Dict, List

from thirdparty.pparse.lib.derive import SourceWindow
from thirdparty.pparse.view import fbs
from thirdparty.pparse.view.base import View


class Cambricon(View):
    PARSER_MODULE = "thirdparty.pparse.lazy.cambricon"
    RESULT_KEY = "cambricon"
    DEFAULT_NAME = "model.cambricon"

    def _value(self) -> Dict[str, Any]:
        return self.root_node()._value

    def functions(self) -> List[Dict[str, Any]]:
        """Entry points with their input and output shapes; the older layout has one, without a name."""
        value = self._value()
        if value.get("variant") == "text":
            shapes = {item["name"]: [dict(dims=item["dims"])] for item in value["blobs"]}
            return [dict(name="", inputs=shapes["input"], outputs=shapes["output"])]
        return [{key: item[key] for key in ("name", "inputs", "outputs")} for item in value.get("functions", [])]

    def segments(self) -> List[Dict[str, Any]]:
        """Stored data and code of the older layout. A segment says nothing about types; its data is half precision."""
        return self._value().get("segments", [])

    def metadata(self) -> Dict[str, Any]:
        value = self._value()
        keep = ("variant", "version", "name", "version_field", "function_count")
        return dict({key: value[key] for key in keep if key in value}, functions=self.functions())

    def regions(self) -> List[Dict[str, Any]]:
        value = self._value()
        window = SourceWindow(self._extraction)
        size = window.remaining(window.start)
        if size is None or "variant" not in value:
            return []
        marks = []
        if value["variant"] == "text":
            marks.append((0, 0x95 + 76, "structure", "version, input and output", "address ranges equal sizes stored later"))
            segments = value["segments"]
            if segments:
                table = value["table"]
                marks.append((table, segments[0]["offset"] - table, "structure", "segment table", "addresses run on without a gap"))
            for item in segments:
                kind = "data" if item["kind"] == "data" else "opaque"
                marks.append((item["offset"], item["nbytes"], kind, f"{item['kind']} segment {item['index']}", "segment table"))
        else:
            marks.append((0, 0x10 + len(value["name"].encode()), "structure", "magic and name", "stored length"))
            marks.append((0x424, 16, "structure", "body offset and size", "the body ends the file"))
            if "function_count" in value:
                marks.append((value["body"][0], 20, "structure", "body header", "open and close marks"))
            for item in value["functions"]:
                marks.append((item["offset"] - 8, 8, "structure", "function size", "open and close marks"))
                marks.append((item["offset"], item["nbytes"], "opaque", f"compiled function {item['name']}", "open and close marks"))
                length = item["offset"] + item["extent"] - item["described"]
                marks.append((item["described"], length, "structure", "inputs, outputs and name", "stored sizes"))
            if value["functions"] and len(value["functions"]) == value["function_count"]:
                marks.append((value["end"] - 4, 4, "structure", "end mark", "end of the body"))
        found: List[Dict[str, Any]] = []
        at = 0
        for offset, length, kind, name, evidence in [*marks, (size, 0, "", "", "")]:
            if offset > at:
                found.append(dict(kind="opaque", name="unknown", offset=at, length=min(offset, size) - at, evidence="between known parts"))
            if length and offset < size:
                found.append(dict(kind=kind, name=name, offset=offset, length=min(length, size - offset), evidence=evidence))
            at = max(at, offset + length)
        return found

    def coverage(self) -> Dict[str, Any]:
        return fbs.coverage(self.regions())
